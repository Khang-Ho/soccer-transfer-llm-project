# Balanced nationality-reading diagnostic

Designed November 4, 2026. Status: user has generated/checked the data and executed
run 1; results and follow-up inspection are in `balanced_nationality_results.md`.
The implementation notes below retain their original pending-execution context.

## Question and scope

Can the from-scratch Transformer copy the correct nationality from a short input
table when a constant-answer strategy is prevented from scoring above one third?
This is a simplified, one-field context task, not a four-format comparison or
query-only memory test. It does not by itself establish general reading ability.

## Prompt and target

Use one CSV header and one data row with exactly three columns:

```text
Player ID,Transfer Date,Country of Citizenship
910000001,2020-01-01,Testland B

player_id=910000001|transfer_date=2020-01-01|field=country_of_citizenship|answer=
```

The supervised answer is `Testland B`, followed by EOS. During generation the
model receives only the prompt, with no appended answer. The nationality is
intentionally visible in the context: extracting it is the task. Keep the current
canonical query and tokenizer; validate that encoding needs no unknown tokens.

## Paired design and split

Create 12 synthetic base identities for training and 6 distinct base identities
for validation. For each identity, generate three alternative prompts: A, B and C.
Only the nationality cell changes within a triplet. ID, date, formatting, input
length and query stay fixed. These are hypothetical alternatives, not a claim
that one real player simultaneously has three nationalities.

| Split | Base identities | A prompts | B prompts | C prompts | Total prompts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 12 | 12 | 12 | 12 | 36 |
| Validation | 6 | 6 | 6 | 6 | 18 |

Assign base identities to splits before creating variants; never distribute an
identity's triplet across splits. Validate disjoint IDs against existing real and
synthetic records. Use seed 42 for deterministic preparation and shuffle example
order rather than feeding a fixed A/B/C cycle.

The same query now has different correct answers depending on its context cell.
This prevents a query/ID-only lookup from solving all three variants. It does not
exclude simpler copying heuristics, which are sufficient for this local task.

## Initial training protocol

- Fresh random model; do not resume or reuse the failed run 2 weights.
- Keep run 2 architecture: width 32, two layers, four heads, feed-forward width
  128, context 2048, dropout 0.1, shared vocabulary 127: 99,136 parameters.
- AdamW learning rate 0.001, weight decay 0.01, batch 4, seed 42, CPU.
- Fixed 1,000 updates, with answer-only cross-entropy and right padding masked.
- Save initial and final predictions, not only teacher-forced loss. Keep training
  random order separate from logging and evaluation.
- Save all prompts/targets, generation outputs, config, hashes and checkpoint in
  new directories. Do not overwrite the earlier datasets or runs.

Budget and settings are initial development choices, not claimed optimal.
Compared with run 2, the task, dataset size, context length in characters and
number of exposures change. A better result cannot be attributed to balancing
alone. This is a task-isolation diagnostic, not an imbalance ablation.

## Evaluate and preserve

Before and after training, greedily generate answers for every train and
validation prompt with a maximum of 48 new tokens. Require exact `Testland X`
and EOS; count incomplete/repetitive output as incorrect. Do not supply answer
characters during generation or repair predictions with a dataset lookup.

Report:

1. Teacher-forced answer-token loss on each full split.
2. Exact-match counts over all 36 train and 18 validation prompts.
3. Per-class counts (A/B/C) and EOS versus budget/context stopping reasons.
4. Number of complete triplets answered correctly: out of 12 train and 6 validation
   identities, how many have all A/B/C alternatives correct?
5. Raw before/after generations and model reload verification.

A system that always answers C and EOS scores exactly 12/36 train, 6/18
validation, and zero complete triplets. Treat this as a calculated reference, not
as a model run. In analysis, consider both accuracy and whether each triplet's
answers follow the edited cell. Prompts within a triplet are related, not
independent observations.

Validation is for development. Do not describe it as an untouched final test set,
and do not infer format superiority, broad generalization, or success on the full
13-field real-data task from this small diagnostic. Additional seeds, broader
records, distractors and more fields would require later experiments.

## Staged work and user-run checkpoints

1. Commit this design and explain it; stop for the user's review.
2. Implement preparation and input checks. Give the user a command to generate
   data and check class counts, disjoint splits and invariant triplet fields.
   Ask them to save terminal output and inspect one complete triplet before training.
3. Implement/adapt the runner for the separate dataset; give the user the exact
   bounded training command. The user runs it and saves screenshots of the command,
   final losses, per-class accuracy, complete-triplet counts and stop reasons.
4. Analyze the user's saved results, append observations and limitations to the
   experiment log, and commit that step before proposing another experiment.

No experiments are executed automatically as part of step 1. Each completed
step is committed on main; pushing remains a separate action.

## Preparation implementation — awaiting user execution

Added `src/modeling/prepare_balanced_nationality.py` and focused tests in
`tests/test_balanced_nationality.py`. The code and commands below have not yet
been execution-tested for this step. The user will run them and report results.

From the project root, run the focused tests first:

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -p test_balanced_nationality.py -v
```

If the tests pass, prepare the files:

```powershell
.venv\Scripts\python.exe -m src.modeling.prepare_balanced_nationality
```

Expected counts (not measured until executed): train 12 identities, 36 examples,
12 answers per nationality; validation 6 identities, 18 examples, 6 per nationality.
The output will be `data/balanced_nationality/train.jsonl`, `validation.jsonl`,
`manifest.json`, and `preview.txt`. Original datasets are not rewritten.

Then verify the saved files without rewriting them:

```powershell
.venv\Scripts\python.exe -m src.modeling.prepare_balanced_nationality --check-only
```

The script checks ID exclusion against the real and original synthetic records,
split separation, canonical prompts, one A/B/C variant per group, equal within-group
input lengths, tokenizer round trips and the context limit. The check-only command
also verifies saved output hashes and source/tokenizer hashes. Existing output
directories are refused during generation; use check-only to inspect a prior run
or a fresh `--out` path to prepare another dataset.

Save screenshots of test results and preparation/check summaries, including counts
and the PASS line. Inspect `preview.txt`: the three prompts should have identical
ID/date/query and differ only in the nationality cell; expected answers appear
separately below each prompt. These are examples for inspection, not model outputs.
Preserve the output folder because `data/` is ignored by Git.

After successful execution, record this as data preparation and validation only.
Do not report model accuracy; no training or generation happens in these commands.

## User-confirmed preparation and preview

The user provided terminal screenshots showing successful generation and
`--check-only`: 36 train prompts (12 A/B/C each), 18 validation prompts (6 each),
and 162 input tokens per prompt. The validation preview showed the same ID/date
and query across three variants, differing only in the nationality cell, with
expected answers clearly outside the prompt. These are preparation checks,
not model-performance results. A focused unit-test result was not provided in
those screenshots, so no executed-test count is claimed here.

## Balanced runner implementation — awaiting user execution

Added `src/modeling/train_balanced_nationality.py` and four focused tests in
`tests/test_balanced_runner.py`. No tests or training were executed by the
assistant for this step. Code is committed for the user to test and run.

The runner checks prepared-file hashes, tokenizer/source hashes and triplet
invariants before creating a new run directory. It snapshots the examples,
tokenizer, data manifest, code/input hashes and configuration. It initializes a
fresh CPU model using the fixed architecture and settings above, without loading
an earlier checkpoint. Training order has a dedicated random generator, separate
from evaluation. No early stopping is used. Results are conditional on the chosen
development settings and seed.

It evaluates all 54 prompts both before and after training, retaining raw prompts,
expected answers, generated token IDs, decoded answers and stop reasons. The
teacher-forced loss is distinct from free generation; generation receives only
the prompt. Scoring recomputes correctness from exact output plus EOS and reports
per-class performance, complete-triplet counts, and constant-C reference scores.
The final checkpoint is reloaded; logits and all 54 final predictions must match.
The final PASS line verifies persistence, not learning success.

From the project root, first run:

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -p test_balanced_runner.py -v
```

Expected: four tests pass. They check perfect scoring, constant-answer scoring,
EOS and complete-triplet requirements, and that generation does not receive an
appended expected answer. Stop and report any failure before training.

Then run the fixed-budget experiment:

```powershell
.venv\Scripts\python.exe -m src.modeling.train_balanced_nationality --steps 1000 --seed 42 --out checkpoints/balanced_nationality_run1
```

The runner does not overwrite an existing run directory. Output phases:

1. Data counts and parameter count (expected 36/18 and 99,136).
2. BEFORE evaluation of all train/validation prompts, saved immediately.
3. Training progress at step 1, every 100 updates and the final step.
4. AFTER evaluation, checkpoint reload check, then FINAL SUMMARY.

Capture the command, test outcome, BEFORE results, final training progress and
AFTER/FINAL SUMMARY. In particular retain per-split loss, exact-match counts,
per-class scores, complete-triplet counts and stop reasons. Use the saved JSON
files if the summary is too long for one screenshot; do not omit failures.

Files under the run directory:

- `config.json`, `data_manifest.json`, `tokenizer.json`: provenance/settings.
- `train_examples.jsonl`, `validation_examples.jsonl`: exact examples used.
- `initial_model.pth`, `model.pth`: initial and final weights (final also includes
  optimizer, random and sampler states; automatic resume is not implemented).
- `metrics.jsonl`: every optimizer update, loss and gradient norm.
- `predictions_before.jsonl`, `predictions_after.jsonl`: all 54 raw generations
  at each stage, with expected answers and exact-match flags.
- `evaluation_before.json`, `evaluation_after.json`: separate stage summaries.
- `summary.json`: combined report and checkpoint verification.

The user must preserve this run directory separately because `checkpoints/` is
ignored by Git. No accuracy or training outcome is recorded until the user runs
the command and shares the results.
