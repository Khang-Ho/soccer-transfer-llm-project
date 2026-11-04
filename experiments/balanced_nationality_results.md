# Balanced nationality diagnostic — results log

Append later runs and inspections without replacing these observations.

## Run 1 — user-executed training, inspected November 4, 2026

**Purpose:** Test a short, balanced nationality-only tabular context task. This is
a development diagnostic, not the four-format football recall experiment.

```powershell
.venv\Scripts\python.exe -m src.modeling.train_balanced_nationality --steps 1000 --seed 42 --out checkpoints/balanced_nationality_run1
```

The user executed the run and provided screenshots. Saved output files were then
read for this report; no additional training or model inference was performed.

**Setup:** Fresh 99,136-parameter model, CPU, seed 42, 1,000 updates, batch 4,
AdamW learning rate 0.001 and weight decay 0.01; 36 train prompts from 12 base
identities, 18 validation prompts from 6 separate identities. Each identity has
matched A/B/C alternatives. Architecture and protocol are in
`balanced_nationality_design.md`; exact settings remain in the run's `config.json`.

| Metric | Train | Validation |
| --- | --- | --- |
| Loss before -> after | 4.8185 -> 0.04427 | 4.8182 -> 0.04427 |
| Exact match before | 0/36 | 0/18 |
| Exact match after | 24/36 (66.7%) | 12/18 (66.7%) |
| A correct after | 12/12 | 6/6 |
| B correct after | 0/12 | 0/6 |
| C correct after | 12/12 | 6/6 |
| Complete triplets after | 0/12 | 0/6 |
| EOS terminations after | 36/36 | 18/18 |

Both checkpoint verification checks passed. Recorded elapsed time was about
34.54 seconds, including evaluation and reload verification.

## Inspection 1 — one validation triplet and all B errors

**Method:** Selected the first validation group in the saved prediction order,
`player_910000000`, date 2020-01-01. Compared its three prompts and confirmed that
only the nationality cell changes. Counted every B prediction in both saved splits.
Recomputed correctness from output plus EOS and checked it against saved summary
counts. No weights were loaded and no new generations were requested.

| Nationality cell / expected answer | Actual prediction | Stop reason | Correct |
| --- | --- | --- | --- |
| Testland A | Testland A | eos | Yes |
| Testland B | Testland C | eos | No |
| Testland C | Testland C | eos | Yes |

The same mapping holds for all saved examples: train A->A 12, B->C 12, C->C 12;
validation A->A 6, B->C 6, C->C 6. Thus all 18 B errors are complete, well-formed
`Testland C` outputs. They are not whitespace errors, truncated outputs, repeated
strings, or missing EOS. The token lists in the inspected triplet also show the
error is at the answer's final nationality letter.

**Interpretation:** Model outputs are sensitive to the edited context in at least
the A-versus-C alternatives, including new validation identities. This is stronger
local evidence than the earlier constant-C probe. However, B is not distinguished
correctly from C, so no identity has a fully correct triplet. The balanced task
shows partial learning, not reliable three-way extraction.

The low loss averages all 11 answer targets (the ten characters in `Testland X`
plus EOS). Most targets are shared across classes. Accurately predicting those
targets can coexist with errors at the single class letter; a small teacher-forced
loss is not an answer-error percentage. The output counts do not reveal whether
B barely loses to C or is strongly disfavored. The reason for this confusion is
not established by these files.

Identical train/validation accuracy does not prove generalization in general;
it describes this small fixed-format task. Since B fails even in train, the
current problem cannot be characterized solely as unseen-identity failure.
Compared with the old 13-field task, many factors changed (task complexity, data,
prompt length and exposures); the improvement cannot be attributed to balancing
alone. No ranking of the four representations follows.

**Evidence:** Source file hashes, the complete selected triplet, all output counts,
and a copy of the saved summary are committed in
`results/balanced_nationality_run1_prediction_audit.json`. Original checkpoint
folders are ignored by Git and should be preserved separately by the user.

**Proposed next step, not yet performed:** Inspect A/B/C next-token probabilities
at the final answer-letter position, with the fixed prefix `Testland `, using the
same checkpoint and matched contexts. This is a teacher-forced diagnostic, not a
replacement for free-generation scoring. Prepare code/commands for the user to
run; compare the B-versus-C margin before selecting another training change.

**Activity-log note:** Reviewed a matched A/B/C validation group and all B outputs
from the balanced experiment. Every B answer was generated as C in both train
and validation, while A/C were correct and all outputs ended normally. Recorded
the systematic confusion and why low loss and 66.7% accuracy do not establish
complete three-way extraction.
