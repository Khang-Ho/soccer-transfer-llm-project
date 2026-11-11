"""Compare original and six-column tables using the saved 3,000-update model."""

import argparse
import csv
import io
import json
from pathlib import Path

import torch

from src.modeling.input_pipeline import CharacterTokenizer
from src.modeling.prepare_balanced_nationality import ROOT, make_prompt, read_jsonl, sha256, validate_dataset
from src.modeling.train_balanced_nationality import generate_predictions, score_predictions
from src.modeling.transformer import ModelConfig, RecallTransformer


def expand_tables(rows):
    """Give each ID fixed synthetic fields, independent of the nationality variant."""
    ranks = {player: rank for rank, player in enumerate(sorted({r['player_id'] for r in rows}))}
    expanded = []
    for row in rows:
        prompt = row['prompt']
        if prompt != make_prompt(row['player_id'], row['transfer_date'], row['answer']):
            raise ValueError('Expected the original canonical three-column prompt')
        table, query = prompt.split('\n\n', 1)
        header, values = list(csv.reader(io.StringIO(table)))
        rank = ranks[row['player_id']]
        buffer = io.StringIO(newline='')
        writer = csv.writer(buffer, lineterminator='\n')
        writer.writerow(header + ['Height (cm)', 'From Club', 'To Club'])
        writer.writerow(values + [170 + rank, f'Synthetic Club {rank + 1}', f'Synthetic Club {rank + 11}'])
        expanded.append({**row, 'prompt': buffer.getvalue() + '\n' + query})
    return expanded


def assert_original_reproduced(original, saved):
    saved_by_id = {row['example_id']: row for row in saved if row['split'] == 'validation'}
    if len(saved_by_id) != len(original):
        raise ValueError('Saved validation predictions do not cover the original rows')
    for row in original:
        if row != saved_by_id.get(row['example_id']):
            raise RuntimeError(f"Original output not reproduced for {row['example_id']}; stop before interpreting the comparison")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT / 'checkpoints/balanced_nationality_run2')
    parser.add_argument('--out', type=Path, default=ROOT / 'experiments/results/expanded_nationality_table_run2.json')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a new --out file to preserve prior evidence')

    names = ('config.json', 'model.pth', 'tokenizer.json', 'train_examples.jsonl',
             'validation_examples.jsonl', 'predictions_after.jsonl')
    hashes = {name: sha256(args.run / name) for name in names}
    config = json.loads((args.run / 'config.json').read_text(encoding='utf-8'))
    generation = config['generation']
    if config['steps'] != 3000 or generation != {'method': 'greedy', 'max_new_tokens': 48, 'requires_eos': True}:
        raise ValueError('Expected the 3,000-update run with its original greedy decoding settings')
    tokenizer = CharacterTokenizer.load(args.run / 'tokenizer.json')
    snapshots = {split: read_jsonl(args.run / f'{split}_examples.jsonl') for split in ('train', 'validation')}
    validate_dataset(snapshots, tokenizer, set())
    rows = snapshots['validation']
    expanded = expand_tables(rows)

    checkpoint = torch.load(args.run / 'model.pth', map_location='cpu', weights_only=True)
    if checkpoint['steps'] != 3000 or checkpoint['model_config'] != config['model']:
        raise ValueError('Checkpoint does not match the saved 3,000-update configuration')
    torch.set_num_threads(config['threads'])
    torch.use_deterministic_algorithms(config['deterministic_algorithms'])
    model = RecallTransformer(ModelConfig(**checkpoint['model_config'])).eval()
    model.load_state_dict(checkpoint['state_dict'])
    lengths = {}
    for label, prompts in [('original', rows), ('expanded', expanded)]:
        sizes = [len(tokenizer.encode(row['prompt'], bos=True, strict=True)) for row in prompts]
        if max(sizes) + generation['max_new_tokens'] > model.config.context_length:
            raise ValueError(f'{label} prompt and generation budget exceed the context limit')
        lengths[label] = {'min': min(sizes), 'max': max(sizes)}

    print('Checking original table against the 18 saved validation answers...', flush=True)
    original = generate_predictions(model, tokenizer, rows, max_new_tokens=generation['max_new_tokens'])
    assert_original_reproduced(original, read_jsonl(args.run / 'predictions_after.jsonl'))
    print('PASS: reproduced all 18 original validation outputs.', flush=True)
    print('Evaluating the same 18 prompts with three extra columns...', flush=True)
    extended = generate_predictions(model, tokenizer, expanded, max_new_tokens=generation['max_new_tokens'])
    if any(sha256(args.run / name) != hashes[name] for name in names):
        raise RuntimeError('A source file changed during comparison')

    pairs = [{'example_id': a['example_id'], 'original': a, 'expanded': b} for a, b in zip(original, extended)]
    summary = {
        'checkpoint_steps': 3000, 'validation_prompts_per_condition': len(pairs),
        'original_reproduced': True, 'source_files_unchanged': True,
        'input_tokens': lengths, 'original': score_predictions(original), 'expanded': score_predictions(extended),
        'correct_to_wrong': sum(a['correct'] and not b['correct'] for a, b in zip(original, extended)),
        'wrong_to_correct': sum(not a['correct'] and b['correct'] for a, b in zip(original, extended)),
        'changed_output': sum((a['prediction'], a['stop_reason']) != (b['prediction'], b['stop_reason'])
                              for a, b in zip(original, extended)),
    }
    report = {
        'run': str(args.run), 'device': 'cpu', 'torch_version': torch.__version__, 'source_sha256': hashes,
        'decoding': generation, 'added_columns': ['Height (cm)', 'From Club', 'To Club'],
        'summary': summary, 'paired_predictions': pairs,
        'limitation': 'One checkpoint and a small paired validation set. Adding columns changes prompt content, length and positions together. No training or format comparison.',
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2)
    print('PAIRED VALIDATION SUMMARY', flush=True)
    print(f"Input tokens (original -> expanded): {lengths['original']} -> {lengths['expanded']}")
    for label in ('original', 'expanded'):
        scores = summary[label]
        exact, triplets = scores['exact_match'], scores['complete_triplets']
        classes = ', '.join(f"{name}: {value['correct']}/{value['total']}" for name, value in scores['by_class'].items())
        print(f"{label}: exact {exact['correct']}/{exact['total']} ({exact['accuracy_percent']:.1f}%), "
              f"triplets {triplets['correct']}/{triplets['total']}; {classes}; stops {scores['stop_reasons']}")
    for key in ('correct_to_wrong', 'wrong_to_correct', 'changed_output'):
        print(f'{key}: {summary[key]}')
    print(f'No training. Paired prompts and predictions saved to {args.out}', flush=True)


if __name__ == '__main__':
    main()
