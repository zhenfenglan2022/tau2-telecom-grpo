# Third-party notices

## τ²-bench (sierra-research/tau2-bench)

This repository distributes material derived from τ²-bench at commit
`989d3285ae669e49503324bdb9981bf14fccedeb`:

- `data/splits/*.txt` and `vendor/stoploss/data/splits/*.txt`: telecom task identifiers;
- `tests/fixtures/replay_episodes.json.gz`: tool outputs, endings and rewards recorded from τ²-bench runs;
- `results/`: task identifiers and short excerpts of tool outputs quoted in reports;
- `results/audit/per-task-counts.json`, `results/t03/`, `results/stoploss/` and `vendor/stoploss/results/`: telecom
  task identifiers in per-task and per-episode labels;
- `data/counterfactual_blind_60.json` and `data/t03_data_synthetic_tasks.json`: new telecom tasks written in the
  τ²-bench task format, with new entity identifiers, for the v2.0 experiments;
- `data/t02_schedule.json`, `data/t03_data_schedule.json`, `data/t03_data_strata.json`,
  `data/t03_data_training_pairs.json` and `data/protected_fingerprints.json`: telecom task identifiers and
  fingerprints of tasks, entities, templates and faults.

The code in `scripts/`, `phase0/` and `vendor/stoploss/` calls τ²-bench as an installed package and does not copy its
source. The τ²-bench license is reproduced below.

```text
MIT License

Copyright (c) 2025 Sierra Research

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Qwen3.5 models

The T02 and T03-Strict weights published on Hugging Face are fine-tunes of
[Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) and are distributed under the
Apache License 2.0, the license of the base model. This repository contains no model weights.
The comparison runs use the unmodified Qwen3.5-4B and Qwen3.5-9B releases.

## BFCL and Gorilla (ShishirPatil/gorilla)

Since v2.0 this repository includes BFCL v4 data and Gorilla code, unchanged, from Gorilla commit
`6ea57973c7a6097fd7c5915698c54c17c5b1b6c8`, licensed under the Apache License 2.0:

- `vendor/stoploss/bfcl/BFCL_v4_simple_python.json`, `BFCL_v4_multiple.json`, `BFCL_v4_irrelevance.json` and
  `vendor/stoploss/bfcl/possible_answer/`: the three BFCL v4 subsets used here and their reference answers;
- `vendor/stoploss/bfcl/reference/*.py`: the BFCL checker modules and the helper modules they import, which
  `vendor/stoploss/bfcl/bfcl_official.py` uses to score the local runs.

`vendor/stoploss/bfcl/manifest.json` records the SHA-256 of the data files and of part of the checker modules, and
`bfcl_official.py` the git blob hash of every checker module it loads. The full Apache License 2.0 text is in
[`vendor/stoploss/bfcl/reference/GORILLA_LICENSE`](vendor/stoploss/bfcl/reference/GORILLA_LICENSE). The scoring
scripts around these files (`score_bfcl.py`, `bfcl_official.py`, `verify_scores.py` and the tests) are this
repository's own code under its MIT license.

`results/ood/bfcl-v4-summary.json`, `results/t03/bfcl-per-item.tsv` and `vendor/stoploss/bfcl/bfcl_scores.json`
report scores on these subsets and contain BFCL item identifiers.
