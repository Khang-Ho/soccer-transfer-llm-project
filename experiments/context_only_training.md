# Context-only training experiment log

Use this file to track the development of the context-reading task. Append new
runs instead of replacing earlier results. Separate measured observations from
possible explanations. This is a development log, not the final comparison of
the four soccer data representations.

## Research question for this stage

Can a small Transformer answer a structured query when the relevant synthetic
transfer record is included in its input? This tests record reading and answer
generation, not query-only recall of real soccer facts.

## Shared setup for runs 1 and 2

- Data: 8 synthetic training players and 2 separate validation players.
- Context-only examples: 320 train and 80 validation, covering four representations
  and ten target fields. Each prompt contains one represented record and a query.
- Model: randomly initialized causal Transformer; 99,136 parameters, 2 layers,
  4 heads, width 32, feed-forward width 128, dropout 0.1, context limit 2048.
- Tokenizer: shared pilot character tokenizer, vocabulary size 127.
- Training: AdamW, learning rate 0.001, default weight decay 0.01, batch size 4,
  seed 42, CPU with 2 threads, PyTorch 2.14.1+cpu.
- Loss: answer-token cross-entropy with teacher forcing; prompt and padding targets
  are ignored. Reported dataset losses are weighted by supervised token count.
- Generation: greedy decoding, maximum 48 new tokens.
- Exact match requires the complete expected answer and EOS termination.
- Diagnostic subset: 40 train and 40 validation prompts (one per target field
  and representation), not all 320/80 examples. Related questions share records,
  so these are not 40 independent players or events.
- Both runs start from scratch. Run 2 increases the update budget, rather than
  continuing from run 1's checkpoint. Saved configurations and data hashes match
  except for steps and output directory.

Source JSONL hashes recorded in both configurations:

```text
train:      329dc4594de0772d50e497d886288c304015e7fb9c29bb7f37b731cf971275c4
validation: 810e49f1a7583e145f5b0c4d0551a1fd70a6171202ee6967faa043d1317de7cc
```

These hashes identify the original mixed-mode files; the training script filters
them to context-only examples before training.

## Results overview

| Run | Updates | Approx. passes over train examples | Train loss before -> after | Validation loss before -> after | Train exact match | Validation exact match | Runtime (s) |
| --- | ---: | ---: | --- | --- | --- | --- | ---: |
| 1 | 100 | 1.25 | 5.0487 -> 2.5142 | 5.0533 -> 2.5976 | 0/40 (0%) | 0/40 (0%) | 65.25 |
| 2 | 1,000 | 12.5 | 5.0487 -> 0.8461 | 5.0533 -> 1.4752 | 0/40 (0%) | 1/40 (2.5%) | 195.81 |

Runtime includes training and evaluation, not just optimizer updates. The passes
estimate is updates * batch size / 320.

## Run 1 — initial context-only test

Recorded: October 29, 2026. Configuration and values verified against saved files.

**Goal:** Check whether a short training run begins to learn the context-query task.

```powershell
.venv\Scripts\python.exe -m src.modeling.train_synthetic --steps 100 --width 32 --batch-size 4 --seed 42 --out checkpoints/context_only_run1
```

**Evidence:** `checkpoints/context_only_run1/config.json`, `summary.json`,
`metrics.jsonl`, `predictions.jsonl`, and `model.pth`.

**Observed:** Loss decreased on both splits, but no diagnostic answer matched.
For synthetic player 900000007, tabular questions about date of birth, height,
and transfer fee produced repetitive text such as `ethethe...000...` rather than
the expected values `1991-04-22`, `164`, and `590000`. The inspected validation
date-of-birth question showed the same pattern. These outputs reached
`max_new_tokens` rather than stopping with EOS. Checkpoint reload reproduced logits.

**Interpretation:** Lower teacher-forced loss did not translate into correct
free-running answers. The inspected failures are not merely minor formatting
differences. They suggest weak conditioning on the requested field and unstable
generation, but do not by themselves identify the underlying cause.

**Next decision:** Increase only the training budget to 1,000 updates while keeping
the other settings unchanged, to test whether more optimization helps.

## Run 2 — increased training budget

Recorded: October 29, 2026. Configuration and values verified against saved files.

**Goal:** Determine whether 10 times as many updates improve generation accuracy.

```powershell
.venv\Scripts\python.exe -m src.modeling.train_synthetic --steps 1000 --width 32 --batch-size 4 --seed 42 --out checkpoints/context_only_run2
```

**Evidence:** `checkpoints/context_only_run2/config.json`, `summary.json`,
`metrics.jsonl`, `predictions.jsonl`, and `model.pth`.

**Observed:** Train loss decreased to 0.8461 and validation loss to 1.4752.
Train exact match stayed at 0/40; validation exact match reached 1/40.
Checkpoint reload reproduced logits. Final train/validation loss gap grew from
about 0.0834 in run 1 to 0.6292 in run 2.

**Interpretation:** More updates improved the teacher-forced objective, but exact
answer generation remains poor. The larger loss gap warrants investigation of
generalization; it is not sufficient by itself to diagnose overfitting. One correct
validation answer does not establish reliable reading or generalization. Its field
and expected value must be inspected to assess whether a common answer could
explain the match. These results do not support ranking the four representations.

**Pending inspection before another training change:**

- Inspect the same date-of-birth, height and fee prompts as in run 1.
- Compare expected and generated answers and their stopping reasons.
- Identify the one correct validation answer and its field/representation.
- Count EOS versus token-budget termination and summarize failures by target field.
- Decide the next diagnostic from these observations, rather than changing several
  hyperparameters at once.

## Follow-up 1 — inspect nationality predictions (November 3, 2026)

**Question:** Does the single correct validation answer provide evidence that the
model reads nationality from the input, or is it consistent with a repeated output?

**Method:** Read all eight `Country of Citizenship` entries in run 2's saved
`predictions.jsonl`. No model weights, prompts, generation settings or training
data were changed; no additional training or inference was performed.

The diagnostic subset uses player 900000007 on train (expected `Testland B`)
and player 900000000 on validation (expected `Testland C`). It contains four
representations of each record, not eight independent players.

| Representation | Train prediction | Validation prediction | Train correct | Validation correct | Stop reason on both |
| --- | --- | --- | --- | --- | --- |
| Tabular | `Testland C` | `Testland C` | No | Yes | `eos` |
| Key-value | `Syntlub Club Club Club Club Club Club Club Cetic` | `Syntlub Club Club Club Club Club Club Club Cetic` | No | No | `max_new_tokens` |
| Flat | `1` | `1` | No | No | `eos` |
| Hierarchical nested | `Synd` | `Synd` | No | No | `eos` |

**Observed:** Within each representation, the model produced the same answer for
the two different records, despite their different expected nationalities. Only
the validation tabular answer matched. Outputs differed across representations,
but none of the inspected train answers was correct.

**Interpretation:** The one validation match is consistent with repeatedly emitting
`Testland C` for these tabular prompts. It is not sufficient evidence of reading
the nationality value. These eight observations do not prove that the model ignores
all input records, always outputs the same nationality, or that any representation
is better. Representation also changes prompt content, length and answer position;
this inspection does not isolate those effects.

**Proposed next step, not yet performed:** Keep the same trained checkpoint and
tabular validation query. Change only the nationality cell in its record to
`Testland A`, `Testland B`, and `Testland C`, then compare generated answers and
stop reasons. The expected answer must follow the changed cell. This controlled
input-change diagnostic tests whether that output responds to the relevant value;
even success would be local evidence, not general reading competence.

**Activity-log note:** Inspected all eight nationality predictions from the
1,000-update run. Found identical train/validation outputs within each format,
so the single correct validation answer does not yet demonstrate reliable
information extraction. Recorded the evidence and planned a controlled input-change
test before further training.

## Follow-up 2 — controlled nationality-cell edit (November 3, 2026)

**Question:** Does the saved run 2 model change its answer when only the nationality
cell of the previously correct tabular validation record changes?

**Method:** Loaded the existing checkpoint and its saved tokenizer on CPU. First
reproduced the original prediction and stop reason. Kept player ID 900000000,
transfer date 2020-01-01, the query, all other cells, model weights and greedy
decoding fixed. Replaced only `Country of Citizenship` with `Testland A`,
`Testland B`, or `Testland C`. Each prompt has 405 input tokens, including BOS;
the generation budget remained 48 tokens. No training was performed. Expected
answers follow the edited cell, not the original dataset label.

| Nationality cell / expected answer | Generated answer | Stop reason | Exact match |
| --- | --- | --- | --- |
| Testland A | Testland C | eos | No |
| Testland B | Testland C | eos | No |
| Testland C (original) | Testland C | eos | Yes |

**Observed:** All three variants generated `Testland C`. The unedited control
reproduced the saved prediction; the checkpoint file hash was unchanged.

**Interpretation:** For this specific record and query, the decoded answer does
not track the nationality cell. The original correct answer is therefore not
convincing evidence of cell-value extraction. This does not prove every internal
activation is insensitive to the edit, nor that the model never uses context.
The 1/3 match is a consequence of this controlled three-value probe, not a new
estimate of general validation accuracy. Three edits to one record are not three
independent held-out players, and this is not a format comparison.

**Reproduction:**

```powershell
.venv\Scripts\python.exe -m src.modeling.probe_nationality
```

The command refuses to overwrite prior evidence; use `--out` with a new JSON path
for another run. Full edited prompts, outputs, token IDs, settings and source
hashes are committed in `experiments/results/nationality_cell_probe_run2.json`.
Cell-edit isolation is covered by tests in `tests/test_nationality_probe.py`.

**Proposed next step, not yet performed:** Inspect how nationality answers are
distributed in synthetic training data and compare model outputs on more records
before choosing a simpler, balanced context-reading diagnostic. No extra training
or hyperparameter changes were made in this step.

**Activity-log note:** Ran a controlled input-change test on the saved model by
changing only one nationality cell. The model answered `Testland C` for all three
values, suggesting the previously correct answer did not reflect reliable reading
of that cell. Saved reproducible code, raw evidence and the limited conclusion.

## Follow-up 3 — nationality distribution audit (November 4, 2026)

**Question:** Is the synthetic task data balanced across nationalities, and how
representative are the previously scored nationality questions?

**Method:** Counted unique source players, then context examples whose target is
nationality, separately for train and validation. Checked answer labels against
source records and input hashes against run 2's saved configuration. Inspected
the nationality subset of the saved predictions. No training or inference.

| Nationality | Train players (n=8) | Train nationality context examples (n=32) | Validation players (n=2) | Validation nationality context examples (n=8) |
| --- | --- | --- | --- | --- |
| Testland A | 1 (12.5%) | 4 (12.5%) | 0 | 0 |
| Testland B | 3 (37.5%) | 12 (37.5%) | 1 (50%) | 4 (50%) |
| Testland C | 4 (50%) | 16 (50%) | 1 (50%) | 4 (50%) |

There are 320 total context train examples and 80 validation examples across all
ten fields; only 32 and 8 respectively ask about nationality. Four formats repeat
each player; they do not increase the number of independent players. These counts
describe the available dataset, not exact example frequency in the shuffled
1,000-update training trajectory.

**Observed:** C is the most frequent nationality in train. A is underrepresented
and absent from validation. The saved per-field diagnostic selects the first
player per format: all four train nationality questions expect B, while all four
validation nationality questions expect C. Thus, the nationality diagnostic does
not cover every available player or every nationality.

**Constant-answer reference:** A hypothetical system that always returns C and
EOS would score 16/32 on all train nationality context examples and 4/8 on all
validation nationality context examples. On the previously saved diagnostic
subset, it would score 0/4 train and 4/4 validation. These are calculated label
frequency references, not new measured model results. The actual model scored
0/4 train and 1/4 validation in the saved nationality subset; its output varies
with representation. The overall 0/40 and 1/40 results across ten fields remain
unchanged.

**Interpretation:** Data imbalance makes a frequent-answer strategy plausible,
and the diagnostic selection can reward it. However, frequencies alone do not
prove that imbalance caused this model's output. Together with the cell-edit test,
these findings argue against interpreting the single validation match as reliable
extraction. Do not infer a format ranking from these few related prompts.

**Proposed next step, not yet performed:** Design a separate, balanced one-field
context-reading diagnostic, covering A/B/C in train and validation and scoring all
held-out prompts. Include label-frequency reference scores and controlled cell
edits. Freeze the existing data and runs as history; define the new task before
training. Improving performance on that simpler task would not itself establish
the full ten-field task or superiority of a representation.

**Reproduction:**

```powershell
.venv\Scripts\python.exe -m src.modeling.audit_nationality_distribution
```

Use a new `--out` path to repeat the audit without replacing prior evidence.
Full counts, per-format counts, source hashes and the saved nationality predictions
are in `experiments/results/nationality_distribution_run2.json`.

**Activity-log note:** Audited nationality balance in the synthetic data and
coverage of the saved evaluation subset. C accounts for 50% of training players,
while the scored validation nationality questions all expect C. Documented why
frequent-answer baselines and broader, balanced diagnostics are needed before
claiming information extraction. No further training was performed.

## Notes on reporting and preservation

- Existing `summary.json` files still contain an old limitation sentence referring
  to validation recall. These runs are context-only; interpret them accordingly.
- A successful checkpoint reload checks saving/loading, not answer correctness.
- The NumPy warning did not prevent these CPU runs from completing.
- `checkpoints/` is ignored by Git. Committing this Markdown file does not back up
  raw predictions or checkpoints. Preserve run folders separately when needed.
- Do not overwrite old run folders. Use a fresh name for each experiment.

## Template for future runs

Copy the section below for each new run and add a row to the overview table.

### Run N — descriptive title

- **Date:**
- **Question/hypothesis:**
- **Change from the previous run:**
- **Settings kept fixed:**
- **Command:**
- **Output folder and input/configuration references:**
- **Training and evaluation example counts:**
- **Train/validation loss before and after:**
- **Exact matches and evaluated sample counts:**
- **Representative predictions and stop reasons:**
- **Runtime and checkpoint verification:**
- **Observations (directly measured):**
- **Possible explanations (not yet proven):**
- **Limitations:**
- **Next action and reason:**
