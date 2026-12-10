# Causal branching text training

This experiment trains the branching architecture on next-token prediction and
multi-hop graph questions expressed as token sequences. The selection goal is
quality on longer contexts and harder problems. A worse tiny-model score does not
establish or rule out a later scaling advantage.

The implementation lives in `src/trlm/branch_text.py`. It keeps multi-head
attention and a gated SiLU FFN inside one recurrent core. All branches and all
reasoning passes reuse exactly those weights. A branch is a private hidden-state
sequence, conditioned by a learned role code. The final prediction uses a learned
per-token softmax over the branches.

Recurrence here is over reasoning depth within a token prefix. This model does
not carry a streaming GRU state across separate text windows or forward calls.

Each branch sees the most recent local window plus its assigned interleaved
remote context chunks. Together the branches cover the past. This encourages
different context views without asserting that they learned different reasoning
strategies. The serial control sees the full causal context.

## Causal shared memory

Every token position has its own shared memory snapshot. Branches read the same
pre-pass snapshot, update their private states, then commit a gated aggregate
write. Memory is indexed by token prefix and reasoning pass; it never averages a
complete sequence into a value subsequently read by an earlier token.

The historical last-token-only branching probe remains available in
`scripts/four_level_branch_probe.py`. A whole-prefix summary is valid for that
probe, because only the token after that prefix is scored. The new implementation
supports loss at **every** token position and tests suffix, padding, and batch
isolation explicitly.

This is the first differentiable training stage: a fixed branch cap and learned
routing. It does not train discrete split, merge, pause, resume, or termination
decisions. Those lifecycle actions need a separate controlled experiment after
the branch-state model learns useful retrieval. More reasoning passes at
validation are an intervention, not a guaranteed improvement.

## Weights

All learned matrices in the branching and serial models, including the tied
embedding/output matrix, branch roles, router, memory, attention, and FFN, use
row-scaled ternary projection. At strength 1 the alphabet is `{-scale, 0, +scale}`.
The per-row scale is derived from the float masters rather than learned separately.
RMS normalization has no learned scale.

Float masters are clamped to `[-1, 1]` after every update. Effective weights stay
within `[-0.125, 0.125]`, including the float warmup. Gradient norm clipping and
AdamW weight decay provide additional optimization controls. Training uses a
15% float warmup, a 70% interpolation to ternary, and a final 15% fully ternary
phase. Checkpoints retain float masters and optimizer state; this is simulated
quantization, not a packed inference implementation.

## Comparison

| Model | Core | Branches | Pilot passes | Weights |
|---|---|---:|---:|---|
| Branch | One shared attention + SwiGLU FFN | 4 | 3 | Ternary at end |
| Serial | Same core and memory mechanism | 1 | 3 | Ternary at end |
| Dense | Two independent Transformer blocks, GELU FFNs | 1 | 2 layers | Full precision |

At vocabulary 2,048, pilot width 128 uses 525,056 learned parameters for the
branching model and exactly 525,056 for the dense control. Width 192 uses 984,192
for each. The serial control uses 384 and 576 fewer parameters respectively,
because it has three fewer role vectors. No unused padding parameters are added.
The dense FFN widths are 257/258 and 385/386.

All models get the same generated examples, text windows, optimizer settings,
effective batch size, and update count. Compute is **not** matched: the branch
model applies its core to four states for each pass. Matching parameters alone
does not establish an advantage per training FLOP. Learning-rate tuning is not
performed separately for each model in the pilot.

## Data and curriculum

WikiText-2 uses its fixed train and validation files, with the source hashes
recorded in the data manifest. A byte-level BPE tokenizer is fitted only to the
training text. Its hash and all special-token IDs accompany every checkpoint.
Reported text perplexity uses this BPE vocabulary; it is not directly comparable
to published word-level WikiText perplexities.

Graph examples contain randomized directed facts, a query node, a requested hop
count, and one answer node. Each key has one successor. Required path edges are
present; distractors and fact order are randomized. The model must follow the
mapping rather than memorize entity identities. A content hash assigns entire
input/answer pairs to disjoint 80/10/10 train/validation/test partitions. The
training runner never samples the graph test partition or accesses text test data.
It reports both full-vocabulary exact accuracy and node-restricted accuracy, plus
an empirical query-ignoring frequency control.

The pilot alternates text and graph updates for 600 steps, using 64, 128, then
256 token contexts and revisiting 1-, 2-, and 4-hop questions. Validation includes
512-token contexts and unseen 8-hop questions, with 64 examples per graph cell.
Those counts are too small to resolve small accuracy differences. The pilot uses
one seed at two widths; it is not a scaling law or evidence of large-model quality.

## Run and resume

Install the appropriate PyTorch build for the hardware first, then:

```bash
python -m pip install -e '.[dev,text]'
pytest
bash scripts/run_branch_text.sh pilot
```

The launcher verifies train/validation checksums, trains the tokenizer if missing,
then resumes existing runs. It leaves the test split untouched. Results go to
`runs/branch-text-pilot/`; each run has `last.pt`, `metadata.json`, `history.json`,
and `result.json`. `last.pt` contains the optimizer and completed step as well as
the model. An interruption loses at most the interval since the last checkpoint.
Changed source, run specification, or data prevents resuming an incomplete run.

To use already prepared data:

```bash
trlm-branch-text --config configs/branch_text_pilot.json \
  --data data/external/branch-bpe-2048 --output runs/branch-text-pilot \
  --device cpu --threads 4 --resume
```

The larger GPU profile uses width 352, an FFN of 1,888, eight branches, six
passes, vocabulary 8,192, three seeds, 10,000 updates per model, and contexts
512 → 1,024 → 2,048. It has 5,748,160 parameters for the branching and dense
models. Use a CUDA or ROCm PyTorch environment:

```bash
bash scripts/run_branch_text.sh scale
```

This configuration is a follow-up recipe, not a completed large-model run or a
guarantee of GPU memory fit. Long-context training retains branch states and
attention activations; effective batch size is 16 through gradient accumulation.
Validation and interventions use more passes, individual branches, and disabled
memory to determine whether those mechanisms help predictions. Acceptance
requires harder-task gains across seeds and model sizes; branch diversity by
itself is insufficient.
