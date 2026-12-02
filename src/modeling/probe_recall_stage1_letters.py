"""Inspect A/B/C probabilities for Stage 1 development prompts, without training."""

import argparse
import json
from pathlib import Path

import torch

from src.modeling.input_pipeline import CharacterTokenizer
from src.modeling.prepare_recall_pilot import ROOT, read_jsonl, sha256
from src.modeling.probe_nationality_probabilities import PREFIX, inspect_letter
from src.modeling.train_balanced_nationality import generate_predictions
from src.modeling.train_recall_stage1 import practice_groups
from src.modeling.transformer import ModelConfig, RecallTransformer


def add_target_comparison(scores, answer):
    if answer not in ('Testland A', 'Testland B', 'Testland C'):
        raise ValueError('Expected one of the three nationality labels')
    target = answer[-1]
    other = max((letter for letter in 'ABC' if letter != target), key=lambda letter: scores[f'p_{letter}'])
    return {**scores, 'expected_letter': target, 'p_expected': scores[f'p_{target}'],
            'strongest_other_country_letter': other,
            'other_minus_expected_probability_points': 100 * (scores[f'p_{other}'] - scores[f'p_{target}']),
            'conditional_letter_correct': scores['greedy_next_token'] == target}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT / 'checkpoints/recall_stage1_run1')
    parser.add_argument('--out', type=Path, default=ROOT / 'experiments/results/recall_stage1_run1_letter_probabilities.json')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Use a new --out filename to preserve prior evidence')

    names = ('config.json', 'model.pth', 'tokenizer.json', 'task_train.jsonl',
             'context_dev.jsonl', 'predictions_after.jsonl', 'evaluation_after.json')
    hashes = {name: sha256(args.run / name) for name in names}
    config = json.loads((args.run / 'config.json').read_text(encoding='utf-8'))
    generation = config['generation']
    if (config['optimizer_input_file'] != 'task_train.jsonl'
            or generation != {'method': 'greedy', 'max_new_tokens': 48, 'requires_eos': True}):
        raise ValueError('Expected a Stage 1 query-practice run with the saved greedy decoding settings')
    for name in ('task_train.jsonl', 'context_dev.jsonl'):
        if hashes[name] != config['dataset_sha256'][name]:
            raise ValueError(f'Snapshot differs from original training inputs: {name}')
    groups = practice_groups(read_jsonl(args.run / 'task_train.jsonl'), read_jsonl(args.run / 'context_dev.jsonl'))
    saved = read_jsonl(args.run / 'predictions_after.jsonl')
    expected_count = sum(map(len, groups.values()))
    by_id = {row['example_id']: row for row in saved}
    if len(by_id) != expected_count or len(saved) != expected_count:
        raise ValueError('Expected all 42 distinct Stage 1 predictions')
    tokenizer = CharacterTokenizer.load(args.run / 'tokenizer.json')
    checkpoint = torch.load(args.run / 'model.pth', map_location='cpu', weights_only=True)
    if checkpoint['stage'] != 1 or checkpoint['steps'] != config['steps'] or checkpoint['model_config'] != config['model']:
        raise ValueError('Checkpoint does not match its Stage 1 configuration')
    torch.set_num_threads(config['threads'])
    torch.use_deterministic_algorithms(config['deterministic_algorithms'])
    model = RecallTransformer(ModelConfig(**checkpoint['model_config'])).eval()
    model.load_state_dict(checkpoint['state_dict'])

    for name, rows in groups.items():
        outputs = generate_predictions(model, tokenizer, rows, max_new_tokens=generation['max_new_tokens'])
        for row in outputs:
            if dict(row, evaluation_group=name) != by_id.get(row['example_id']):
                raise RuntimeError(f"Saved generation not reproduced: {row['example_id']}; stop before interpretation")
    print('PASS: reproduced all 42 saved Stage 1 generations.', flush=True)

    results = []
    for row in groups['context_development']:
        old = by_id[row['example_id']]
        recomputed_correct = old['prediction'] == row['answer'] and old['stop_reason'] == 'eos'
        if old['correct'] != recomputed_correct:
            raise ValueError('Saved correctness flag disagrees with the exact-match rule')
        result = {**row, 'saved_prediction': old['prediction'], 'saved_stop_reason': old['stop_reason'],
                  'saved_correct': recomputed_correct, 'free_generation_has_shared_prefix': old['prediction'].startswith(PREFIX),
                  **add_target_comparison(inspect_letter(model, tokenizer, row['prompt']), row['answer'])}
        # Check that a forced-prefix probe and free generation agree if this
        # generation actually reached the same prefix and emitted a following token.
        ids = tokenizer.encode(PREFIX, strict=True)
        emitted = old['generated_token_ids']
        if result['free_generation_has_shared_prefix'] and len(emitted) > len(ids):
            if emitted[len(ids)] != result['greedy_next_token_id']:
                raise RuntimeError('Forced-prefix choice disagrees with the matching free-generation path')
        results.append(result)
    if any(sha256(args.run / name) != digest for name, digest in hashes.items()):
        raise RuntimeError('A source artifact changed during inspection')

    wrong = [row for row in results if not row['saved_correct']]
    report = {
        'run': str(args.run), 'source_sha256': hashes, 'probe_sha256': sha256(Path(__file__)),
        'torch_version': torch.__version__, 'device': 'cpu', 'forced_prefix': PREFIX,
        'saved_generations_reproduced': expected_count, 'development_examples': len(results),
        'saved_wrong_count': len(wrong), 'conditional_letter_correct_count': sum(r['conditional_letter_correct'] for r in results),
        'method': 'Full-vocabulary softmax after the common Testland-space prefix, with no target letter appended. Greedy token excludes PAD/BOS/UNK as in saved generation.',
        'wrong_examples': wrong, 'all_development_examples': results,
        'limitation': 'Conditional next-character probabilities, not whole-answer accuracy or calibrated confidence. Does not establish the cause of errors or guarantee that more updates will fix them.',
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2)

    print('STAGE 1 DEVELOPMENT LETTER PROBE')
    print(f"Saved full-answer score: {len(results)-len(wrong)}/{len(results)}; "
          f"correct-prefix letter score: {report['conditional_letter_correct_count']}/{len(results)}.")
    print('Previously wrong examples (full-vocabulary probabilities; positive margin favors another country letter):')
    for row in wrong:
        print(f"ID {row['player_id']}, expected {row['expected_letter']}, saved {row['saved_prediction']!r}; "
              f"P(A) {row['p_A']:.3%}, P(B) {row['p_B']:.3%}, P(C) {row['p_C']:.3%}, "
              f"P(other tokens) {row['p_other_tokens']:.3%}; "
              f"{row['strongest_other_country_letter']}-expected margin "
              f"{row['other_minus_expected_probability_points']:.3f} percentage points; "
              f"next {row['greedy_next_token']!r}, free prefix matched {row['free_generation_has_shared_prefix']}")
    print('Matched development groups (all 18 examples):')
    for player in sorted({r['player_id'] for r in results}):
        group = sorted([r for r in results if r['player_id'] == player], key=lambda r: r['answer'])
        print(f"ID {player}: " + '; '.join(
            f"{r['expected_letter']}->{r['greedy_next_token']} (P(A/B/C) "
            f"{100*r['p_A']:.2f}/{100*r['p_B']:.2f}/{100*r['p_C']:.2f}%)" for r in group))
    print(f'No training or Stage 2. Evidence saved to {args.out}', flush=True)


if __name__ == '__main__':
    main()
