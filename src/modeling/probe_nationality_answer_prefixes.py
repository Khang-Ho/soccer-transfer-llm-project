"""Compare saved free answers and correct-prefix predictions at offsets 0 and +69."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from src.modeling.input_pipeline import CharacterTokenizer
from src.modeling.prepare_balanced_nationality import ROOT, sha256
from src.modeling.probe_nationality_first_token_offsets import first_token, read_json
from src.modeling.probe_nationality_position_shift import shifted_positions
from src.modeling.transformer import ModelConfig, RecallTransformer

OFFSETS = {'original': 0, 'shifted': 69}


def first_difference(expected, actual):
    """Return a zero-based mismatch index, including an early EOS or missing token."""
    for index, (target, picked) in enumerate(zip(expected, actual)):
        if target != picked:
            return index
    return min(len(expected), len(actual)) if len(expected) != len(actual) else None


def token_text(tokenizer, token_id):
    if token_id is None:
        return '<missing>'
    if 0 <= token_id < len(tokenizer.SPECIAL):
        return tokenizer.SPECIAL[token_id]
    return tokenizer.decode([token_id])


def token_at(tokens, index):
    return tokens[index] if index < len(tokens) else None


def summarize_prefixes(examples, tokenizer):
    summary = []
    for index, first in enumerate(examples[0]['prefix_predictions']):
        rows = [example['prefix_predictions'][index] for example in examples]
        target_ids = sorted({r['target_token_id'] for r in rows})
        summary.append({
            'answer_step_one_based': index + 1,
            'given_prefix': first['given_prefix'],
            'expected_tokens': [token_text(tokenizer, token_id) for token_id in target_ids],
            'correct': sum(r['correct'] for r in rows),
            'total': len(rows),
            'mean_expected_probability': sum(r['expected_probability'] for r in rows) / len(rows),
            'picked_tokens': dict(Counter(r['picked_token'] for r in rows)),
            'letter_correct_by_class': {
                letter: {'correct': sum(r['correct'] for r in rows if r['expected_token'] == letter),
                         'total': sum(r['expected_token'] == letter for r in rows)}
                for letter in 'ABC'
            } if index == 9 else None,
        })
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT / 'checkpoints/balanced_nationality_run2')
    parser.add_argument('--shift', type=Path, default=ROOT / 'experiments/results/nationality_position_shift_run2.json')
    parser.add_argument('--out', type=Path, default=ROOT / 'experiments/results/nationality_answer_prefixes_run2.json')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a new --out file to preserve prior evidence')

    config_path, model_path, tokenizer_path, validation_path = (
        args.run / name for name in ('config.json', 'model.pth', 'tokenizer.json', 'validation_examples.jsonl')
    )
    sources = {p: sha256(p) for p in (config_path, model_path, tokenizer_path, validation_path, args.shift)}
    saved = read_json(args.shift)
    if (saved['offset'] != OFFSETS['shifted'] or not saved['original_outputs_reproduced']
            or any(saved['source_sha256'][p.name] != sources[p]
                   for p in (config_path, model_path, tokenizer_path, validation_path))):
        raise ValueError('Expected unchanged sources from the saved +69 probe')
    config = read_json(config_path)
    if config['steps'] != 3000 or config['generation']['method'] != 'greedy':
        raise ValueError('Expected the saved 3,000-update greedy configuration')
    tokenizer = CharacterTokenizer.load(tokenizer_path)
    pairs = saved['paired_predictions']
    validation = [json.loads(line) for line in validation_path.read_text(encoding='utf-8').splitlines()]
    if len(pairs) != 18 or len(validation) != 18 or len({r['example_id'] for r in validation}) != 18:
        raise ValueError('Expected 18 distinct validation prompts')
    prepared = []
    for row, pair in zip(validation, pairs):
        if any(pair[label].get(k) != v for label in OFFSETS for k, v in row.items()):
            raise ValueError('Saved prompt pairs do not match the validation snapshot in order')
        if row['answer'] not in ('Testland A', 'Testland B', 'Testland C'):
            raise ValueError('Unexpected answer format')
        prompt = tokenizer.encode(row['prompt'], bos=True, strict=True)
        targets = tokenizer.encode(row['answer'], eos=True, strict=True)
        if len(prompt) != 162 or len(targets) != 11 or len(prompt) + len(targets) - 1 + max(OFFSETS.values()) > config['model']['context_length']:
            raise ValueError('Unexpected prompt/answer length or position outside embedding table')
        prepared.append((row, pair, prompt, targets))

    torch.set_num_threads(config['threads'])
    torch.use_deterministic_algorithms(config['deterministic_algorithms'])
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=True)
    if checkpoint['steps'] != 3000 or checkpoint['model_config'] != config['model']:
        raise ValueError('Checkpoint and configuration disagree')
    model = RecallTransformer(ModelConfig(**checkpoint['model_config'])).eval()
    model.load_state_dict(checkpoint['state_dict'])

    conditions = {}
    for label, offset in OFFSETS.items():
        examples = []
        with shifted_positions(model, offset):
            for row, pair, prompt, targets in prepared:
                free = pair[label]
                actual = free['generated_token_ids']
                if (tokenizer.decode(actual) != free['prediction']
                        or (free['stop_reason'] == 'eos') != (bool(actual) and actual[-1] == tokenizer.eos_id)):
                    raise ValueError('Saved answer does not match its emitted tokens or stop reason')
                mismatch = first_difference(targets, actual)
                predictions = []
                for index, target in enumerate(targets):
                    result = first_token(model, tokenizer, prompt + targets[:index], target)
                    # The correct prefix is also the free prefix up to the first error.
                    if index < len(actual) and (mismatch is None or index <= mismatch):
                        if result['picked_token_id'] != actual[index]:
                            raise RuntimeError(f"Saved free path not reproduced at {label}, {row['example_id']}, step {index + 1}")
                    predictions.append({
                        'given_prefix': tokenizer.decode(targets[:index]),
                        'target_token_id': target, 'expected_token': token_text(tokenizer, target),
                        'prediction_position_zero_based': offset + len(prompt) + index - 1,
                        **result,
                    })
                examples.append({
                    'example_id': row['example_id'], 'expected_answer': row['answer'],
                    'saved_prediction': free['prediction'], 'saved_stop_reason': free['stop_reason'],
                    'first_free_error': None if mismatch is None else {
                        'step_one_based': mismatch + 1,
                        'expected': token_text(tokenizer, token_at(targets, mismatch)),
                        'picked': token_text(tokenizer, token_at(actual, mismatch)),
                    },
                    'prefix_predictions': predictions,
                })
        errors = Counter((e['first_free_error']['step_one_based'], e['first_free_error']['expected'],
                          e['first_free_error']['picked']) for e in examples if e['first_free_error'] is not None)
        conditions[label] = {
            'offset': offset, 'free_exact_token_matches': len(examples) - sum(errors.values()),
            'first_free_error_counts': [{'step_one_based': n, 'expected': expect, 'picked': pick, 'count': count}
                                        for (n, expect, pick), count in sorted(errors.items())],
            'correct_prefix_summary': summarize_prefixes(examples, tokenizer), 'examples': examples,
        }

    if any(sha256(path) != digest for path, digest in sources.items()):
        raise RuntimeError('A source artifact changed during this probe')
    report = {
        'source_sha256': {str(path): digest for path, digest in sources.items()},
        'probe_sha256': sha256(Path(__file__)), 'torch_version': torch.__version__, 'checkpoint_steps': 3000,
        'conditions': conditions,
        'method': 'First mismatch from saved greedy token IDs; then predict each token plus EOS using the correct preceding answer tokens. Probabilities mask PAD/BOS/UNK as in greedy generation.',
        'limitation': 'After a free answer diverges, correct-prefix predictions are diagnostic only. They are not whole-answer accuracy or evidence of a particular internal cause.',
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2)

    print('PASS: saved greedy choices reproduced where free and correct prefixes agree.')
    print('SAVED FREE GENERATION: FIRST ERROR')
    for label, condition in conditions.items():
        print(f"{label}: exact tokens {condition['free_exact_token_matches']}/18; "
              f"first errors {json.dumps(condition['first_free_error_counts'])}")
    print('CORRECT-PREFIX NEXT-TOKEN SUMMARY (original vs +69)')
    for original, shifted in zip(*(c['correct_prefix_summary'] for c in conditions.values())):
        print(f"Step {original['answer_step_one_based']:2}: prefix {original['given_prefix']!r}; "
              f"expected {original['expected_tokens']}; "
              f"original {original['correct']}/18 (mean P {original['mean_expected_probability']:.2%}); "
              f"shifted {shifted['correct']}/18 (mean P {shifted['mean_expected_probability']:.2%}), "
              f"picked {json.dumps(shifted['picked_tokens'])}")
    print('Final-letter scores by target class:')
    for label, condition in conditions.items():
        print(f"{label}: {json.dumps(condition['correct_prefix_summary'][9]['letter_correct_by_class'])}")
    print(f'No training. Evidence saved to {args.out}')


if __name__ == '__main__':
    main()
