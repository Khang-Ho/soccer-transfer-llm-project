# Pilot: from reading a table to recalling a fact

Status: data prepared by the user; revised Stage 1 passed in the user's run.
Stage 2 runner is written, awaiting
user-run tests and training; recall results are not available yet.

Question: Can the model answer a nationality query about an ID whose nationality
was shown in a CSV record during training, when the record is absent at evaluation
and no corresponding query–answer pair was used for training?

Use only synthetic tabular records and one field. Labels A/B/C are balanced and
shuffled across IDs; the three independent groups use separate IDs. The twelve
recall IDs each have one fixed fact. They are absent from Stage 1, then included
in Stage 2 as record text. They are **not** held out from all training. The six
context development IDs use A/B/C variations for checking extraction without
updating weights. They do not enter Stage 2 or the recall score.

| File | Contents | Use |
| --- | --- | --- |
| `task_train.jsonl` | 12 practice IDs, each with a context and a query-only QA example | Stage 1, answer-only loss |
| `context_dev.jsonl` | 6 new IDs × 3 nationality variants | Development check, evaluation only |
| `recall_corpus.jsonl` | 12 different IDs, each with a CSV header and one row | Stage 2, next-character loss on record text only |
| `recall_eval.jsonl` | The same 12 Stage 2 IDs, with query-only and context prompts and expected answers | Recall and reading checks, evaluation only |

Stage 1 teaches the response format and checks that query-only answering can work
on practice facts. The pilot should start from random weights, with no pretrained
checkpoint. Stage 2 starts from that same Stage 1 checkpoint. When Stage 2 uses
`corpus_example`, it must consume only `recall_corpus.jsonl` and only its `text`
field. Never append `recall_eval.jsonl` answers or contexts to Stage 2 training or
select a checkpoint by repeatedly inspecting its recall score. The answer is
deliberately present in the source CSV row; it is never appended to an eval prompt.

## Comparison to implement after reviewing the data

- Keep the twelve recall questions identical before and after corpus training.
  Use greedy generation and require the exact label plus EOS. A fixed answer is
  correct on 4/12 cases. Report raw predictions and per-class scores as well.
- Separately score the same recall IDs with their records supplied, at both
  checkpoints. Score the Stage 1 practice queries before and after Stage 2 to
  check whether record-only training disrupted the response format or earlier
  associations. These checks are separate from recall.
- Report matched changes (wrong to right and right to wrong) instead of treating
  the two evaluations as independent samples. Checkpoint choice, training budgets
  and any additional control are to be fixed before training. One small seed is
  exploratory. An improvement above the fixed-answer reference would motivate a
  repeat, ideally with shuffled corpus labels evaluated against the originals to
  check whether answers track the facts supplied. A low score is not evidence of
  no memorization if the model cannot follow the query or has forgotten the format.
- Do not use the 1,000-question real soccer evaluation here. The pilot cannot
  establish that the model remembers real soccer facts or rank any of the formats.

## Stage 1 run protocol — awaiting user execution

The initial fixed budget is 3,000 Stage 1 updates, seed 42, batch 4, CPU with two
threads, fresh 99,136-parameter Transformer (width 32, two layers, four heads,
feed-forward width 128, context 2048, dropout 0.1), AdamW learning rate 0.001,
weight decay 0.01 and gradient clipping 1.0. Optimize answer tokens plus EOS only.
These are exploratory settings, not an established adequate budget.

The runner checks data hashes and split integrity before training. Only the 24
rows from `task_train.jsonl` enter optimizer batches. The development examples
never update weights; recall files are used for data-integrity checks only and
their facts/questions are neither trained nor scored during Stage 1.

Evaluate three groups separately before and after training: 12 practice context
questions, 12 practice query-only questions, and all 18 context development
questions. Use greedy decoding with 48 new tokens maximum and exact answer plus
EOS. Record loss, per-class scores, stop reasons, raw outputs, and development
triplets. Stage 2 readiness requires 12/12, 12/12 and 18/18. This is a conservative
pilot development rule, not an independent test result or general benchmark.
If not met, stop and inspect failures rather than running corpus training.

The program ends after Stage 1 regardless of readiness. It preserves the initial
weights, final model/optimizer/sampler states, exact practice/development examples,
tokenizer, manifests, code/input hashes, every update's metrics, before/after
evaluations and raw predictions. Checkpoint reload must match logits and all 42
final generations. Reload PASS is distinct from the Stage 1 readiness check.
There is no automatic resume and no automatic Stage 2 execution.

User commands, from the project root:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_recall_stage1.py -v
.\.venv\Scripts\python.exe -m src.modeling.train_recall_stage1 --steps 3000 --seed 42 --out checkpoints/recall_stage1_run1
```

Run training only after all four focused tests pass. Neither tests nor training
have been run by the assistant for this implementation step. Capture test output,
the training command/final step, `STAGE 1 FINAL SUMMARY` (all three groups), gate
status, and checkpoint verification. Preserve the output folder separately because
`checkpoints/` is ignored by Git. When the user shares the results, analyze the
groups before designing the Stage 2 runner or choosing another budget.

Stage 2 is provisionally planned as 1,000 record-only updates from the approved
Stage 1 checkpoint. Fix its runner, evaluation groups and controls before running
it; do not silently append real recall QA supervision to obtain a better score.

## Stage 1 revision: context triplets — preparation pending user execution

The user-run original Stage 1 scored 12/12 on each practice mode and 14/18 on
context development, so the readiness gate was not passed. All four development
errors were substitutions to C (three B and one A); conditional letter probes
favored C by large margins. These observations do not prove an ID-lookup shortcut,
but original practice contexts could be answered using each ID's fixed query fact.

Prepare a separate dataset using `prepare_recall_context_triplets`: preserve the
12 practice IDs and their 12 query-only examples; replace the 12 fixed context
examples with 36 A/B/C variants, one triplet per ID. Context is authoritative in
these hypothetical alternatives, while no-context queries retain the original
fixed fact. This deliberate contrast requires learning to use supplied context
instead of blindly applying the fixed ID association.

Development and recall files are copied byte-for-byte, with hashes checked.
No recall ID enters practice. Original data are not rewritten. The revised
manifest is versioned separately and is not supported by the old Stage 1 runner.
The future runner should draw 2 context and 2 query-only examples per batch;
uniform sampling of 48 rows would instead give context 75% of examples. Data and
batch construction both change, so this is a revised protocol, not an isolated
causal test of only the triplets. Readiness targets would become 36/36 context,
12/12 query-only and 18/18 development; no Stage 2 readiness is claimed yet.

First run `python -m unittest discover -s tests -p test_recall_context_triplets.py -v`
using the project virtual environment. If all three tests pass, run:

```powershell
.\.venv\Scripts\python.exe -m src.modeling.prepare_recall_context_triplets
.\.venv\Scripts\python.exe -m src.modeling.prepare_recall_context_triplets --check-only
```

Expected output: 12 IDs, 36 context examples (12 per label), 12 unchanged query-only
examples (4 per label), and unchanged development/recall checks. Inspect the new
`data/recall_bridge_context_triplets/preview.txt` and save count/check screenshots.
No tests, generation or training were run by the assistant for this preparation
step. Review user-run data checks before adapting the runner.

### Context-triplet runner — user execution pending

The user supplied screenshots showing three preparation tests passing, successful
generation and check-only validation, and the preview with A/B/C contexts plus
one fixed query-only fact for the same ID. The new data contain 36 context and
12 query-only examples; development/recall files are unchanged.

Added a separate `train_recall_context_triplets` runner; the original runner is
unchanged. Start from fresh weights with the same architecture, 3,000-update budget,
seed 42 and optimizer settings as original Stage 1. Draw exactly two context and
two query-only examples each update, cycling shuffled lists independently. The
context, query-only and batch-order streams use seeds 42, 43 and 44. Record actual
sampling totals and exposure for every row. At 3,000 updates each mode receives
6,000 samples; this does not imply equal exposure per distinct row because context
has three times as many rows. This protocol changes data and batch construction,
so improvements cannot be attributed to either factor alone.

Evaluate all 36 practice-context, 12 practice-query and 18 development examples
before and after training. Report complete triplets for context/development as
well as per-class scores and stopping reasons. The readiness rule is 36/36,
12/12, 18/18. Checkpoint reload must reproduce logits and all 66 final predictions;
that persistence check is separate from the learning gate. Always stop after
Stage 1; neither corpus training nor recall scoring occurs in this runner.

The assistant checked syntax only; the user runs tests and training:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_recall_triplet_runner.py -v
.\.venv\Scripts\python.exe -m src.modeling.train_recall_context_triplets --steps 3000 --seed 42 --out checkpoints/recall_stage1_triplets_run1
```

Proceed to training only after all four tests pass. Save the test output, command
and final update, `CONTEXT-TRIPLET STAGE 1 FINAL SUMMARY`, sampling totals and gate
status. The run directory contains before/after predictions and evaluations,
settings/data/code hashes, exact practice/development input snapshots, initial and
final model states, per-step sampling indices and `sampling_summary.json`.
No automatic resume is implemented. Preserve the ignored checkpoint directory
separately and review results before deciding on Stage 2.

## Stage 2 protocol — runner prepared, user execution pending

The user-run revised Stage 1 achieved 36/36 practice context, 12/12 query-only and
18/18 development, with 6,000 samples per practice mode. All four sampler tests
passed in the provided screenshot. The source checkpoint is
`checkpoints/recall_stage1_triplets_run1/model.pth`. This establishes task readiness
on the small development set, not corpus-based recall.

`train_recall_stage2` starts from that passed checkpoint and the verified dataset.
It evaluates all 90 questions before corpus training: 36 practice context, 12
practice query-only, 18 development context, 12 recall query-only and the same
12 recall identities with their records provided. Before updates it must reproduce
all 66 stored Stage 1 answers. This also creates the recall baseline, which must
not be mistaken for evaluation on facts already shown in Stage 1.

Optimize only the twelve `recall_corpus.jsonl` text fields with next-character
loss, including EOS. No practice QA rehearsal or recall QA supervision. Use the
same model/tokenizer, a **new** AdamW optimizer at lr 0.001 and weight decay 0.01,
batch 4, gradient clip 1.0, fixed 1,000 updates, CPU, seed 42. Reset the dropout
random seed explicitly at the start of Stage 2; shuffle corpus rows with a
separate seeded generator. Do not load Stage 1 optimizer history. These choices
are exploratory and may disrupt query behavior; the retention checks measure it.

Evaluate identical groups after the fixed budget, save paired outcomes by example
identity, and compute wrong-to-correct/correct-to-wrong counts. Report corpus loss
separately from question-answer loss and generated exact match. The reference
always-answer score for recall is 4/12, not a newly executed model. Restore the
final checkpoint and verify logits plus all 90 answers. Do not choose a checkpoint
or change the budget based on interim recall scores. No shuffled-label control,
additional seeds, real soccer facts or format comparison is included in this run.

User commands from the project root:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_recall_stage2.py -v
.\.venv\Scripts\python.exe -m src.modeling.train_recall_stage2 --steps 1000 --seed 42 --out checkpoints/recall_stage2_run1
```

Run training only if all four focused tests pass. The assistant checked syntax
only and did not execute tests or training for this implementation step. Capture
test output, the command/final update, the 66-answer reproduction PASS, and
`STAGE 2 FINAL SUMMARY`, keeping all five group scores and corpus loss visible.
Preserve the ignored run folder: config, exact corpus and evaluation inputs,
initial/final checkpoints, per-update corpus indices, before/after losses and
predictions, paired changes and combined summary. The saved source hashes tie the
new run to the passed Stage 1 checkpoint. Automatic resume is not implemented.

## User-run data preparation

From the project root:

```powershell
.\.venv\Scripts\python.exe -m src.modeling.prepare_recall_pilot
.\.venv\Scripts\python.exe -m src.modeling.prepare_recall_pilot --check-only
```

Run the second command after the first succeeds. It verifies saved hashes and
rebuilds the seeded dataset in memory to compare, without rewriting files. The
script also checks allowed characters, context length, ID separation, balanced
labels and exact correspondence between the corpus rows and recall labels.
Generation refuses to overwrite an existing directory; use `--check-only` or a
new `--out` path when appropriate.

Save a screenshot of `RECALL PILOT DATA SUMMARY` through the final `PASS` and
inspect `data/recall_bridge_pilot/preview.txt`. It should show a different practice
ID, then the same recall ID as both a CSV-only training record and a query-only
evaluation example. Save the dataset folder and manifest separately because
`data/` is ignored by Git. No model is loaded and no runner is executed here.
