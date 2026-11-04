"""Audit synthetic nationality balance without training or inference."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


VALUES = ('Testland A', 'Testland B', 'Testland C')
FIELD = 'Country of Citizenship'


def read_jsonl(path):
    with path.open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle]


def distribution(values):
    counts = Counter(values)
    if set(counts) - set(VALUES):
        raise ValueError('Unexpected nationality')
    total = sum(counts.values())
    return {'total': total, 'counts': {v: counts[v] for v in VALUES},
            'percentages': {v: 100 * counts[v] / total if total else 0 for v in VALUES}}


def audit_split(records, examples, predictions):
    lookup = {r['Player ID']: r for r in records}
    if len(lookup) != len(records):
        raise ValueError('Player records must be unique for this audit')
    context = [r for r in examples if r['mode'] == 'context']
    nationality = [r for r in context if r['target_field'] == FIELD]
    for r in context:
        if r['player_id'] not in lookup:
            raise ValueError('Unknown player in examples')
    for r in nationality:
        if r['answer'] != lookup[r['player_id']][FIELD]:
            raise ValueError('Example answer disagrees with source record')
    diagnostic = [r for r in predictions if r['target_field'] == FIELD]
    for r in diagnostic:
        if r['answer'] != lookup[r['player_id']][FIELD]:
            raise ValueError('Diagnostic answer disagrees with source record')
    return {
        'unique_players': distribution(r[FIELD] for r in records),
        'all_context_examples': len(context),
        'nationality_context_answers': distribution(r['answer'] for r in nationality),
        'nationality_answers_by_structure': {
            s: distribution(r['answer'] for r in nationality if r['structure'] == s)
            for s in sorted({r['structure'] for r in nationality})},
        'saved_nationality_diagnostic': {
            'expected': distribution(r['answer'] for r in diagnostic),
            'unique_players': sorted({r['player_id'] for r in diagnostic}),
            'correct': sum(r['correct'] for r in diagnostic),
            'total': len(diagnostic),
            'predictions': [
                {k:r[k] for k in ('player_id','structure','answer','prediction','stop_reason','correct')}
                for r in diagnostic],
        },
        'constant_Testland_C_baseline': {
            'all_nationality_context': {'correct': sum(r['answer']=='Testland C' for r in nationality), 'total':len(nationality)},
            'saved_nationality_diagnostic': {'correct':sum(r['answer']=='Testland C' for r in diagnostic), 'total':len(diagnostic)},
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/synthetic'))
    parser.add_argument('--run', type=Path, default=Path('checkpoints/context_only_run2'))
    parser.add_argument('--out', type=Path, default=Path('experiments/results/nationality_distribution_run2.json'))
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Use a new output path; prior evidence must be preserved')
    config_path = args.run/'config.json'
    config = json.loads(config_path.read_text(encoding='utf-8'))
    predictions_path = args.run/'predictions.jsonl'
    predictions = read_jsonl(predictions_path)
    hashes = {}
    results = {}
    player_sets = []
    for split in ('train','validation'):
        examples_path = args.data/f'{split}.jsonl'
        records_path = args.data/f'{split}_records.jsonl'
        for path in (examples_path, records_path):
            hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        if hashes[str(examples_path)] != config['data_hashes'][split]:
            raise ValueError(f'{split} data changed since the recorded training run')
        records = read_jsonl(records_path)
        player_sets.append({r['Player ID'] for r in records})
        results[split] = audit_split(records,read_jsonl(examples_path),[r for r in predictions if r['split']==split])
    if player_sets[0] & player_sets[1]:
        raise ValueError('Train/validation players overlap')
    for path in (config_path,predictions_path):
        hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    report = {'method':'Counts of source players, context nationality targets and saved diagnostic prompts.',
              'input_hashes':hashes,'source_examples_match_training_run':True,
              'splits':results,
              'limitations':'Counts describe available examples, not exact exposure during the shuffled 1000 updates. Repeated formats are not independent players. A majority label alone does not establish why the model emitted it. No retraining or inference.'}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2),encoding='utf-8')
    for split,result in results.items():
        print(split, json.dumps({k:result[k] for k in ('unique_players','nationality_context_answers','constant_Testland_C_baseline')}))
    print(f'Evidence saved to {args.out}; no training or inference performed.')


if __name__=='__main__':
    main()
