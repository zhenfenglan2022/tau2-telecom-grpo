# Third-party notices

## τ²-bench (sierra-research/tau2-bench)

This repository distributes material derived from τ²-bench at commit
`989d3285ae669e49503324bdb9981bf14fccedeb`:

- `data/splits/*.txt`: telecom task identifiers;
- `tests/fixtures/replay_episodes.json.gz`: tool outputs, endings and rewards recorded from τ²-bench runs;
- `results/`: task identifiers and short excerpts of tool outputs quoted in reports;
- `results/audit/per-task-counts.json`: telecom task identifiers.

The code in `scripts/` calls τ²-bench as an installed package and does not copy its source.
The τ²-bench license is reproduced below.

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

The T02 weights published on Hugging Face are a fine-tune of
[Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) and are distributed under the
Apache License 2.0, the license of the base model. This repository contains no model weights.
The comparison runs use the unmodified Qwen3.5-4B and Qwen3.5-9B releases.

## BFCL (ShishirPatil/gorilla)

`results/ood/bfcl-v4-summary.json` reports scores on three BFCL v4 subsets, computed with the
dataset and checker of Gorilla commit `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8`. No BFCL data
or code is included here.
