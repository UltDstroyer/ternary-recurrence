# Ternary Recurrent LM

An experimental byte-level language model that reuses a compact ternary transformer core,
writes intermediate ideas to external memory, and can stop when its predictions stabilize.

For the causal branching text-training experiment with an FFN, bounded ternary
weights, longer contexts, and multi-hop questions, see
[`docs/branch_text_training.md`](docs/branch_text_training.md).

Training diagnostics that separate precision, optimizer bounds, and retrieval
curricula are in [`docs/graph_training_diagnostics.md`](docs/graph_training_diagnostics.md).

The current experiment independently tests loop conditioning, low-rank per-loop adapters,
chunk-level memory, progressive supervision, staged memory, gradual ternarization, teacher
distillation, and prediction-stability halting. It also tests a combination of the mechanisms
that were promising in a one-seed pilot.

For the local CPU comparison of the shared-core four-level model, expanded
shared-memory branches, and an untied Transformer, see
[`docs/expanded_branch_cpu.md`](docs/expanded_branch_cpu.md).
For the RX 7700 XT ROCm GPU setup, see
[`docs/expanded_branch_rocm.md`](docs/expanded_branch_rocm.md).

## Run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python scripts/download_wikitext2.py
pytest
trlm-ablate --config configs/improvements.json --output results/improvements.json
trlm-ablate --config configs/long_training.json --output results/long_training.json
trlm-ablate --config configs/size_matched.json --output results/size_matched.json
trlm-ablate --config configs/quantization_levels.json --output results/quantization_levels.json
```

To run the GPU-only 10,000-step confirmation comparing the 3-level baseline with the
uniform 4-level model across seeds 19, 23, and 29:

```bash
bash scripts/run_four_level_vs_ternary_10k.sh
```

The launcher detects local Unix and Windows virtual environments, verifies that CUDA is
available, downloads WikiText-2 if needed, and resumes from
`results/four_level_vs_ternary_10k.json`. It checkpoints the JSON and CSV outputs after every
completed seed/model pair.

The runner checkpoints after every variant. Add `--resume` to skip completed seed/variant
pairs after an interruption.

The focused long-training suite compares six controls and prior winners over exactly
1,048,576 sampled training tokens per model and three seeds.

The size-matched suite reallocates the large separate-block model's estimated packed
inference footprint to wider ternary reusable-core models. It compares several divisions of
that fixed byte budget between shared feed-forward capacity and pass-specific adapters.

The quantization-level suite holds the winning wide architecture fixed while comparing
3-, 4-, and 5-level weight alphabets over the same three seeds and training budget.

The completed three-seed results and interpretation are in
[`docs/results-improvements.md`](docs/results-improvements.md), with raw JSON and CSV in
`results/`.

The focused million-token follow-up is in
[`docs/results-long-training.md`](docs/results-long-training.md), with its raw data in
`results/long_training.json` and `results/long_training.csv`.

The packed-size-matched scaling experiment is in
[`docs/results-size-matched.md`](docs/results-size-matched.md), with recovered summary data
in `results/size_matched_summary.csv`.

The 3-, 4-, and 5-level comparison is in
[`docs/results-quantization-levels.md`](docs/results-quantization-levels.md), with the exact
aggregate values in `results/quantization_levels_summary.csv` and complete per-run data in
`results/quantization_levels.json` and `results/quantization_levels.csv`.

The experiment uses WikiText-2's predefined train and validation splits. The test split is
downloaded but deliberately left untouched. Ternary weights are simulated during training;
packed inference size is an analytical estimate rather than the current checkpoint size.
