# Pilot: from reading a table to recalling a fact

Status: design and data preparation script only. Runner and results pending.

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
