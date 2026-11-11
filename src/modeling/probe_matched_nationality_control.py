"""Compare six-column nationality prompts with a length-matched filler control."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from src.modeling.input_pipeline import CharacterTokenizer
from src.modeling.prepare_balanced_nationality import ROOT, read_jsonl, sha256, validate_dataset
from src.modeling.probe_expanded_nationality_table import assert_original_reproduced, expand_tables
from src.modeling.train_balanced_nationality import generate_predictions, score_predictions
from src.modeling.transformer import ModelConfig, RecallTransformer


def make_control(row, tokenizer):
    """Mask only the appended cells, preserving spaces, punctuation and offsets."""
    table, query = row['prompt'].split('\n\n', 1)
    header, values = table.split('\n')
    masked_lines = []
    allowed_positions = set()
    offset = 0
    for line in (header, values):
        cells = line.split(',')
        if len(cells) != 6:
            raise ValueError('Expected six unquoted cells in the expanded table')
        cursor = offset + len(','.join(cells[:3])) + 1
        for cell in cells[3:]:
            allowed_positions.update(range(cursor, cursor + len(cell)))
            cursor += len(cell) + 1
        masked = [''.join('x' if c.isalpha() else '0' if c.isdigit() else c for c in cell)
                  for cell in cells[3:]]
        masked_lines.append(','.join(cells[:3] + masked))
        offset += len(line) + 1
    prompt = '\n'.join(masked_lines) + '\n\n' + query
    old_ids = tokenizer.encode(row['prompt'], bos=True, strict=True)
    new_ids = tokenizer.encode(prompt, bos=True, strict=True)
    changed = {i - 1 for i, (a, b) in enumerate(zip(old_ids, new_ids)) if a != b}
    if len(old_ids) != len(new_ids) or not changed or not changed <= allowed_positions:
        raise ValueError('Control must preserve token count and change only the extra cells')
    return {**row, 'prompt': prompt}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT / 'checkpoints/balanced_nationality_run2')
    parser.add_argument('--prior', type=Path, default=ROOT / 'experiments/results/expanded_nationality_table_run2.json')
    parser.add_argument('--out', type=Path, default=ROOT / 'experiments/results/matched_nationality_control_run2.json')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a new --out file to preserve prior evidence')

    prior_hash = sha256(args.prior)
    prior = json.loads(args.prior.read_text(encoding='utf-8'))
    names = ('config.json', 'model.pth', 'tokenizer.json', 'train_examples.jsonl',
             'validation_examples.jsonl', 'predictions_after.jsonl')
    hashes = {name: sha256(args.run / name) for name in names}
    if hashes != prior['source_sha256']:
        raise ValueError('Source files do not match the saved expanded-table comparison')
    config = json.loads((args.run / 'config.json').read_text(encoding='utf-8'))
    generation = config['generation']
    if config['steps'] != 3000 or generation != {'method': 'greedy', 'max_new_tokens': 48, 'requires_eos': True}:
        raise ValueError('Expected the original 3,000-update checkpoint and decoding settings')

    tokenizer = CharacterTokenizer.load(args.run / 'tokenizer.json')
    snapshots = {s: read_jsonl(args.run / f'{s}_examples.jsonl') for s in ('train', 'validation')}
    validate_dataset(snapshots, tokenizer, set())
    rows = snapshots['validation']
    expanded_rows = expand_tables(rows)
    controls = [make_control(row, tokenizer) for row in expanded_rows]
    # Check that every version still holds one fixed table/query per A/B/C group.
    for variant in (expanded_rows, controls):
        groups = {}
        for row in variant:
            groups.setdefault(row['group_id'], set()).add(row['prompt'].replace(row['answer'], '<COUNTRY>'))
        if any(len(prompts) != 1 for prompts in groups.values()):
            raise ValueError('A/B/C variants differ outside their nationality cell')

    checkpoint = torch.load(args.run / 'model.pth', map_location='cpu', weights_only=True)
    if checkpoint['steps'] != 3000 or checkpoint['model_config'] != config['model']:
        raise ValueError('Checkpoint does not match the saved configuration')
    torch.set_num_threads(config['threads'])
    torch.use_deterministic_algorithms(config['deterministic_algorithms'])
    model = RecallTransformer(ModelConfig(**checkpoint['model_config'])).eval()
    model.load_state_dict(checkpoint['state_dict'])

    variants = {'original': rows, 'expanded': expanded_rows, 'control': controls}
    predictions = {}
    lengths = {}
    print('PASS: matched expanded/control token positions outside the added cells for all 18 prompts.', flush=True)
    for label, inputs in variants.items():
        sizes = [len(tokenizer.encode(r['prompt'], bos=True, strict=True)) for r in inputs]
        if max(sizes) + generation['max_new_tokens'] > model.config.context_length:
            raise ValueError(f'{label} prompt and generation budget exceed the context limit')
        lengths[label] = {'min': min(sizes), 'max': max(sizes)}
        print(f'Evaluating {label}: {len(inputs)} prompts...', flush=True)
        predictions[label] = generate_predictions(model, tokenizer, inputs, generation['max_new_tokens'])
        if label != 'control':
            assert_original_reproduced(predictions[label], [p[label] for p in prior['paired_predictions']])
            print(f'PASS: reproduced all {len(inputs)} saved {label} outputs.', flush=True)

    if sha256(args.prior) != prior_hash or any(sha256(args.run / n) != hashes[n] for n in names):
        raise RuntimeError('A source file changed during comparison')
    paired = [{label: predictions[label][i] for label in variants} for i in range(len(rows))]
    expanded_to_control = {
        'wrong_to_correct': sum(not p['expanded']['correct'] and p['control']['correct'] for p in paired),
        'correct_to_wrong': sum(p['expanded']['correct'] and not p['control']['correct'] for p in paired),
        'changed_output': sum((p['expanded']['prediction'], p['expanded']['stop_reason']) !=
                              (p['control']['prediction'], p['control']['stop_reason']) for p in paired),
    }
    scores = {label: score_predictions(outputs) for label, outputs in predictions.items()}
    control_outputs = dict(Counter(row['prediction'] for row in predictions['control']))
    report = {
        'run': str(args.run), 'prior_comparison': str(args.prior), 'prior_comparison_sha256': prior_hash,
        'source_sha256': hashes, 'device': 'cpu', 'torch_version': torch.__version__, 'decoding': generation,
        'control': 'Letters in the extra headers and values become x; digits become 0. Spaces and punctuation stay fixed.',
        'matched_positions_verified': True, 'saved_original_and_expanded_outputs_reproduced': True,
        'input_tokens': lengths, 'scores': scores, 'expanded_to_control': expanded_to_control,
        'control_output_counts': control_outputs, 'paired_predictions': paired,
        'limitation': 'Tests sensitivity to the exact added strings at fixed positions. Filler is itself an unfamiliar input; failure does not isolate prompt length, position or general layout effects.',
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2)

    print('MATCHED CONTROL SUMMARY', flush=True)
    print('Input tokens:', json.dumps(lengths))
    for label, score in scores.items():
        exact, groups = score['exact_match'], score['complete_triplets']
        classes = ', '.join(f"{name}: {counts['correct']}/{counts['total']}" for name, counts in score['by_class'].items())
        print(f"{label}: exact {exact['correct']}/{exact['total']}; "
              f"triplets {groups['correct']}/{groups['total']}; {classes}; stops {score['stop_reasons']}")
    print('Expanded -> control:', json.dumps(expanded_to_control))
    print('Most common control outputs:', json.dumps(Counter(control_outputs).most_common(5)))
    print(f'No training. Paired prompts and outputs saved to {args.out}', flush=True)


if __name__ == '__main__':
    main()
