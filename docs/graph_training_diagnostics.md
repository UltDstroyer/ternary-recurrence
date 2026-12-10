# Training diagnostics for branching text QA

These experiments investigate the failed graph reasoning in the short mixed-text
pilot. They train symbolic graph questions only; improvements do not establish a
gain in general language modeling or large-model scaling.

Every question contains shuffled directed facts and a query. Answers are scored
over the full 2,048-token vocabulary. The tokenizer, 128 entity IDs, content-hash
train/validation partitions, shared attention/FFN core, and parameter counts are
the same as the causal branching pilot. Test data remains untouched.

## Controls

| Variant | Precision | Master bound | Effective bound | Learning rate |
|---|---|---:|---:|---:|
| branch_float | Floating point | 1 | 0.125 | 0.003 |
| branch_ternary | Ternary from the first update | 1 | 0.125 | 0.003 |
| serial_float | Floating point, one branch | 1 | 0.125 | 0.003 |
| dense_float | Two full-precision Transformer blocks | Unclipped | Unclipped | 0.003 |
| branch_float_projected | Floating point | 0.125 | 0.125 | 0.003 |
| branch_ternary_projected | Ternary from the first update | 0.125 | 0.125 | 0.003 |
| branch_float_low_lr | Floating point | 1 | 0.125 | 0.001 |
| dense_float_low_lr | Two full-precision Transformer blocks | Unclipped | Unclipped | 0.001 |

The floating-point and ternary branch controls have identical random parameter
initialization, topology, parameter counts, case seeds, and clipping bounds within
each bound setting. The only forward difference is projection strength 0 versus
1. Floating controls do not round weights; they retain the branch architecture's
effective weight clipping. All variants retain gradient clipping and AdamW decay.

The projected variants test whether letting master parameters accumulate outside
the effective clipping range hinders learning. A saturated effective float weight
does not change when its master moves farther beyond the clipping boundary. The
straight-through gradient still updates that master. This is a suspected
optimization problem, not a demonstrated explanation of the original quality gap.

## Learning gates

First, each model attempts to memorize a fixed pool of 64 one-hop questions with
six facts. It needs at least 98% pool accuracy on two successive checks. This is
an optimization check; pool memorization does not demonstrate graph reasoning.

Next it trains on fresh one-hop graphs with two facts, then six facts. Each stage
needs at least 90% validation accuracy on two successive checks before advancing.
Checks use 256 fixed development examples. A separate set of 256 validation
examples is scored after every stage and is not used for advancement. Maximum
step counts bound each experiment. Failed gates stop harder-task training.

Two-fact questions admit 50% expected accuracy from randomly copying a fact value
while ignoring the query. The six-fact equivalent is 16.7%. Reports include this
baseline as well as uniform guessing among 128 entities (0.78%); merely exceeding
the latter does not demonstrate query-sensitive retrieval.

Models get identical ordered examples within equivalent stages. Early stopping
can give them different total update counts. This measures quality under bounded
training budgets, with update counts, supervised answers, and a core-application
proxy recorded. It is not a FLOP-matched comparison.

## Run

Prepare the pilot data with `scripts/run_branch_text.sh pilot`, or use the existing
`data/external/branch-bpe-2048` tokenizer and arrays. Then:

```bash
python -m trlm.graph_diagnostics --config configs/graph_training_diagnostics.json \
  --data data/external/branch-bpe-2048 --output runs/graph-diagnostics --resume
python -m trlm.graph_diagnostics --config configs/graph_projected_diagnostics.json \
  --data data/external/branch-bpe-2048 --output runs/graph-diagnostics --resume
python -m trlm.graph_diagnostics --config configs/graph_low_lr_diagnostics.json \
  --data data/external/branch-bpe-2048 --output runs/graph-diagnostics --resume
```

Use `--only NAME` for one variant. Checkpoints contain optimizer state, gate state,
precision strength, stage progress, counters, source hashes, and data provenance.
Each directory contains `metadata.json`, `history.json`, `last.pt`, and a final
`result.json`. The final grid varies context, hop count, and inference passes.

After one-hop learning is established, the follow-up comparisons should vary
context, hop count, quantization, and trained recurrent depth independently.
Warm-started ternary training must finish its ramp and pass a fully ternary gate;
an intermediate floating-point score cannot count as a ternary success.

## Copy-first follow-up

`configs/graph_copy_curriculum.json` tests a different preparation strategy:
learn to copy the value in a single fact, then answer one-hop queries with two,
six, and fourteen facts. Copying one fact is a prerequisite exercise and admits
a perfect query-ignoring answer; it is not evidence of retrieval or reasoning.
The two-fact and larger gates require query-sensitive performance above those
copying baselines. There is no fixed-pool memorization warm-up in this recipe.

The bounded floating and ternary branches both project master and effective
weights into [-0.125, 0.125]. A separate floating branch control trains with
random depths from 2, 3, 4, and 6, while the fixed-depth model trains at 3 passes.
The standard dense control has the same parameter count. All use learning rate
0.001 and otherwise share the copy-first curriculum and case seeds.

These follow-ups retain each stage's best eligible checkpoint according to its
development accuracy, breaking ties by loss. A ternary/ramp checkpoint is eligible
only after reaching full quantization. A separate validation set is used for the
reported stage score. Gate, stage-score, and final-grid cases are explicitly
disjoint and unique, which matters for the finite single-fact question universe.
Updates spent after the selected checkpoint still count toward training cost.

```bash
python -m trlm.graph_diagnostics --config configs/graph_copy_curriculum.json \
  --data data/external/branch-bpe-2048 --output runs/graph-diagnostics --resume
```

`--only NAME` can run controls independently. Summary filenames include the
configuration and optional experiment name, preventing concurrent writers from
overwriting one another. Intermediate-step and failed-gate interruptions are
covered by exact resume tests. Source file hashes, rather than the branch's
current commit pointer, determine code identity for resuming.

## Attention-supervision follow-up

`configs/graph_attention_supervision.json` forks the selected two-fact checkpoints
and compares continued answer-only training with an auxiliary supporting-fact
attention loss. The floating branch forks share the identical starting weights.
The dense and ternary controls also receive the same additional type of label.

The training-only observer in `src/trlm/attention_teacher.py` derives the final
supporting edge from the known graph. It supervises the lowest position-bias head
in each branch that can see the supporting value position. Other heads remain
unconstrained by this auxiliary objective. No parameters, prediction inputs,
attention masks, or inference-time operations are added. Behavioral tests check
that attaching and removing the observer leaves predictions and parameter counts
unchanged. Evaluation never calls the label-derivation or auxiliary-loss function.

This supplies extra information during training, so gains must be attributed to
the supervised recipe rather than to architecture alone. These labels are readily
available for synthetic graphs; comparable labels are not generally available for
arbitrary natural-language reasoning. Answer-only and supervised results are
reported separately. Recurrent-depth variation remains a separate branch control.

## Longer budgets, dense depth, and gradual ternarization

`configs/graph_long_onehop.json` holds two-fact retrieval fixed for up to 6,000
additional updates with batch size 32. It starts from the selected earlier
checkpoints, uses answer loss alone, and requires two checks at 95% to stop early.
It compares floating branches, ternary branches, and the two-layer dense control.

`configs/graph_three_layer_control.json` adds a three-layer dense baseline at the
same 525,056-parameter budget. Its GELU FFN widths are 86, 86, and 87. The original
two-layer baseline remains unchanged at 257 and 258; its initial parameter hash
is checked against the earlier implementation. Extra depth reallocates capacity
from the dense FFNs to attention, rather than adding unused parameters.

`configs/graph_gradual_qat.json` forks an immutable learned floating checkpoint
into a floating continuation and a gradual-ternary continuation. Both use the same
starting weights, new case seeds, batch size 32, learning rate 0.0005, and 2,000
updates before any increase in difficulty. The ternary fork ramps over 1,200
updates and then trains fully projected. Additional distractors and hops are
introduced only after the full-precision or fully ternary validation gate passes.

The saved experiment uses `branch_float_long/best_learned_float_snapshot.pt`, an
immutable copy of the selected checkpoint at update 3,200. The archive retains
the snapshot, its exact parent provenance, and an independent validation probe.
To repeat the recipe after completing a new long run, copy its selected
`best_onehop_2facts_long.pt` to that snapshot filename before launching the QAT
configuration. A new run may select a different checkpoint; record its hash.

All completed and unsuccessful runs can be exported with:

```bash
python scripts/report_graph_diagnostics.py --runs runs/graph-diagnostics \
  --output graph-diagnostics-report
```

## Completed one-seed diagnostic result

The 23 completed runs were followed by a shared audit of 512 fresh two-fact
questions, excluded from earlier gating and scoring sets. The longer always-ternary
run scored 48.83%, while the selected gradual-ternary precision-transition
checkpoint scored 95.31%. Its paired floating control scored 94.73%. The tested
two-layer dense control scored 77.93% and the three-layer control scored 54.10%.
All have 525,056 learned parameters. The successful lineage used answer loss only.

The result is limited to two-fact lookup. Subsequent six-fact training failed its
learning gate: floating and ternary fresh validation accuracies were 17.97% and
15.62%, near the 16.7% random fact-value baseline. The later checkpoints also lost
most of their two-fact skill. Preserve `best_precision_transition.pt` for the
successful milestone rather than using the later failed-stage `last.pt`.

These diagnostics show that learning before ternarization can preserve a small
retrieval behavior. They do not establish broad language-model gains or a scaling
advantage. Only seed 19 was trained, and the dense controls do not use the branch
model's hard weight clipping. `scripts/audit_graph_diagnostics.py` reproduces the
shared fresh-case audit and verifies source, parameter counts, bounds, checkpoint
histories, and the common initialization of the two precision-transition forks.
