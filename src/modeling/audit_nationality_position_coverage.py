"""Count training and probe position coverage from saved text artifacts only."""

import argparse
import json
from collections import Counter
from pathlib import Path

from src.modeling.input_pipeline import CharacterTokenizer
from src.modeling.prepare_balanced_nationality import ROOT, read_jsonl, sha256


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def describe_span(start, stop, training_length):
    """Use a half-open span internally; report inclusive zero-based positions."""
    return {
        'positions_zero_based': [start, stop - 1],
        'total_positions': stop - start,
        'outside_training_positions': max(0, stop - max(start, training_length)),
    }


def describe_condition(rows, tokenizer, offset, training_length, context_length):
    per_example = []
    for row in rows:
        length = len(tokenizer.encode(row['prompt'], bos=True, strict=True))
        generated = len(row['generated_token_ids'])
        if not length or not generated:
            raise ValueError('Expected a nonempty prompt and saved completion')
        # Greedy generation forwards the prompt, then forwards again for each
        # additional token. The last emitted token is never fed back in.
        final_forward_end = offset + length + generated - 1
        if final_forward_end > context_length:
            raise ValueError('Saved positions exceed the configured embedding table')
        per_example.append({
            'example_id': row['example_id'],
            'prompt': describe_span(offset, offset + length, training_length),
            'all_positions_looked_up_during_generation': describe_span(offset, final_forward_end, training_length),
            'generated_tokens': generated,
            'first_answer_prediction_uses_position': offset + length - 1,
        })
    prompt_counts = Counter(r['prompt']['outside_training_positions'] for r in per_example)
    generated_counts = Counter(r['all_positions_looked_up_during_generation']['outside_training_positions']
                               for r in per_example)
    return {
        'examples': len(per_example),
        'prompt_position_ranges': sorted({tuple(r['prompt']['positions_zero_based']) for r in per_example}),
        'outside_training_prompt_counts': dict(sorted(prompt_counts.items())),
        'outside_training_all_forward_counts': dict(sorted(generated_counts.items())),
        'first_answer_prediction_positions': sorted({r['first_answer_prediction_uses_position'] for r in per_example}),
        'per_example': per_example,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT / 'checkpoints/balanced_nationality_run2')
    parser.add_argument('--matched', type=Path, default=ROOT / 'experiments/results/matched_nationality_control_run2.json')
    parser.add_argument('--shift', type=Path, default=ROOT / 'experiments/results/nationality_position_shift_run2.json')
    parser.add_argument('--out', type=Path, default=ROOT / 'experiments/results/nationality_position_coverage_run2.json')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a new --out file to preserve prior evidence')

    config_path = args.run / 'config.json'
    train_path = args.run / 'train_examples.jsonl'
    tokenizer_path = args.run / 'tokenizer.json'
    metrics_path = args.run / 'metrics.jsonl'
    summary_path = args.run / 'summary.json'
    paths = [config_path, train_path, tokenizer_path, metrics_path, summary_path, args.matched, args.shift]
    hashes = {str(path): sha256(path) for path in paths}
    config = read_json(config_path)
    matched, shift = read_json(args.matched), read_json(args.shift)
    if config['steps'] != 3000 or read_json(summary_path)['steps'] != config['steps']:
        raise ValueError('Expected a completed 3,000-update run')
    for name, path in [('config.json', config_path), ('train_examples.jsonl', train_path), ('tokenizer.json', tokenizer_path)]:
        if any(report['source_sha256'][name] != hashes[str(path)] for report in (matched, shift)):
            raise ValueError(f'Training and probe artifacts disagree on {name}')
    if (matched['source_sha256']['model.pth'] != shift['source_sha256']['model.pth']
            or shift['prior_comparison_sha256'] != hashes[str(args.matched)]):
        raise ValueError('Saved probes do not trace to the same comparison and checkpoint')
    metrics = read_jsonl(metrics_path)
    if [row['step'] for row in metrics] != list(range(1, config['steps'] + 1)):
        raise ValueError('Training step log is incomplete')

    tokenizer = CharacterTokenizer.load(tokenizer_path)
    train = read_jsonl(train_path)
    if not train or (config['steps'] * config['batch_size']) < len(train):
        raise ValueError('The saved run does not cover one complete training pass')
    context_length = config['model']['context_length']
    lengths = set()
    for row in train:
        prompt = tokenizer.encode(row['prompt'], bos=True, strict=True)
        completion = tokenizer.encode(row['answer'], eos=True, strict=True)
        # Mirrors training_data.answer_example: input_ids = ids[:-1].
        if len(prompt) + len(completion) > context_length:
            raise ValueError('Training example exceeds context limit')
        lengths.add((len(prompt), len(completion), len(prompt) + len(completion) - 1))
    if len(lengths) != 1:
        raise ValueError('This audit assumes uniform training sequence lengths and no batch padding')
    prompt_length, answer_length, training_length = lengths.pop()

    original_rows = [pair['original'] for pair in shift['paired_predictions']]
    expanded_rows = [pair['expanded'] for pair in matched['paired_predictions']]
    control_rows = [pair['control'] for pair in matched['paired_predictions']]
    shifted_rows = [pair['shifted'] for pair in shift['paired_predictions']]
    original_by_id = {r['example_id']: r for r in original_rows}
    if len(original_by_id) != 18 or len(original_rows) != 18:
        raise ValueError('Expected 18 distinct validation examples')
    for rows in (expanded_rows, control_rows, shifted_rows):
        if len(rows) != 18 or {r['example_id'] for r in rows} != set(original_by_id):
            raise ValueError('Probe conditions do not cover the same validation examples')
    if any(r['prompt'] != original_by_id[r['example_id']]['prompt'] for r in shifted_rows):
        raise ValueError('Shifted prompt text differs from the original')

    conditions = {
        name: describe_condition(rows, tokenizer, offset, training_length, context_length)
        for name, rows, offset in [('original', original_rows, 0), ('expanded', expanded_rows, 0),
                                   ('control', control_rows, 0), ('shifted', shifted_rows, shift['offset'])]
    }
    if any(sha256(path) != hashes[str(path)] for path in paths):
        raise RuntimeError('A source artifact changed during the audit')
    report = {
        'method': 'Reconstruct training and inference position indices from saved tokens. No model loaded.',
        'training': {'examples': len(train), 'updates': config['steps'], 'prompt_tokens': prompt_length,
                     'answer_tokens_including_eos': answer_length, 'forward_input_tokens': training_length,
                     'input_positions_zero_based': [0, training_length - 1],
                     'answer_prediction_positions_zero_based': [prompt_length - 1, training_length - 1]},
        'conditions': conditions, 'source_sha256': hashes,
        'limitation': 'Positions outside the training input span were never looked up in training forwards. '
                      'This does not measure whether their weights changed (e.g. via weight decay) or isolate their effect on accuracy.',
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2)

    print('POSITION COVERAGE SUMMARY (zero-based)')
    print(f'Training: {len(train)} examples; {prompt_length} prompt + {answer_length} target tokens incl. EOS; '
          f'{training_length} forward input tokens; positions 0..{training_length - 1}.')
    print(f'Answer/EOS prediction positions in training: {prompt_length - 1}..{training_length - 1}.')
    for name, condition in conditions.items():
        print(f"{name}: prompt positions {condition['prompt_position_ranges']}; "
              f"first-answer prediction position {condition['first_answer_prediction_positions']}; "
              f"outside train (prompt): {condition['outside_training_prompt_counts']}; "
              f"outside train (including generation forwards): {condition['outside_training_all_forward_counts']}")
    print('Count format: {number of positions outside training: number of examples}.')
    print(f'PASS: saved artifacts checked; no model loaded, inference or training. Evidence: {args.out}')


if __name__ == '__main__':
    main()
