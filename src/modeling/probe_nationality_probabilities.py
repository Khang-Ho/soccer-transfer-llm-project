"""Inspect the final A/B/C answer letter; no training or weight updates."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from src.modeling.input_pipeline import CharacterTokenizer
from src.modeling.prepare_balanced_nationality import VALUES, read_jsonl, validate_dataset
from src.modeling.transformer import ModelConfig, RecallTransformer

PREFIX = 'Testland '


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def describe_logits(logits, tokenizer):
    if logits.ndim != 1 or not torch.isfinite(logits).all():
        raise ValueError('Expected a finite vector of vocabulary logits')
    probabilities = torch.softmax(logits, dim=-1)
    ids = {letter: tokenizer.encode(letter, strict=True)[0] for letter in 'ABC'}
    abc = {letter: float(probabilities[index]) for letter, index in ids.items()}
    allowed_logits = logits.clone()
    allowed_logits[[tokenizer.pad_id, tokenizer.bos_id, tokenizer.unk_id]] = -torch.inf
    winner = int(allowed_logits.argmax())
    if winner < 4:
        winner_text = tokenizer.SPECIAL[winner]
    else:
        winner_text = tokenizer.decode([winner])
    return {
        'p_A': abc['A'], 'p_B': abc['B'], 'p_C': abc['C'],
        'p_other_tokens': float(probabilities.sum()) - sum(abc.values()),
        'C_minus_B_probability_points': 100 * (abc['C'] - abc['B']),
        'C_minus_B_logit': float(logits[ids['C']] - logits[ids['B']]),
        'greedy_next_token_id': winner, 'greedy_next_token': winner_text,
    }


@torch.no_grad()
def inspect_letter(model, tokenizer, prompt):
    # This fixed shared prefix contains neither the expected letter nor EOS.
    ids = tokenizer.encode(prompt + PREFIX, bos=True, strict=True)
    if len(ids) > model.config.context_length:
        raise ValueError('Context limit exceeded; cannot truncate this probe')
    inputs = torch.tensor([ids], dtype=torch.long)
    return describe_logits(model(inputs)['logits'][0, -1], tokenizer)


def summarize(rows):
    result = {}
    for split in ('train', 'validation'):
        selected = [r for r in rows if r['split'] == split and r['answer'] == 'Testland B']
        margins = [r['C_minus_B_probability_points'] for r in selected]
        result[split] = {
            'B_examples': len(selected),
            'B_next_letter_wins': sum(r['greedy_next_token'] == 'B' for r in selected),
            'C_next_letter_wins': sum(r['greedy_next_token'] == 'C' for r in selected),
            'mean_p_B': sum(r['p_B'] for r in selected) / len(selected),
            'mean_p_C': sum(r['p_C'] for r in selected) / len(selected),
            'C_minus_B_probability_points_min': min(margins),
            'C_minus_B_probability_points_max': max(margins),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('checkpoints/balanced_nationality_run1'))
    parser.add_argument('--out', type=Path, default=Path('experiments/results/balanced_nationality_run1_letter_probabilities.json'))
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Use a new --out filename to preserve earlier evidence')
    torch.set_num_threads(2)
    checkpoint_path = args.run / 'model.pth'
    tokenizer_path = args.run / 'tokenizer.json'
    prediction_path = args.run / 'predictions_after.jsonl'
    source_paths = [checkpoint_path, tokenizer_path, prediction_path, args.run / 'config.json',
                    args.run / 'train_examples.jsonl', args.run / 'validation_examples.jsonl']
    hashes = {str(path): digest(path) for path in source_paths}
    tokenizer = CharacterTokenizer.load(tokenizer_path)
    saved = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    model = RecallTransformer(ModelConfig(**saved['model_config'])).eval()
    model.load_state_dict(saved['state_dict'])
    snapshots = {s: read_jsonl(args.run / f'{s}_examples.jsonl') for s in ('train', 'validation')}
    validate_dataset(snapshots, tokenizer, set())
    originals = read_jsonl(prediction_path)
    by_id = {r['example_id']: r for r in originals}
    if len(by_id) != 54 or len(originals) != 54:
        raise ValueError('Expected all 54 saved predictions')
    rows = []
    for split in ('train', 'validation'):
        for example in snapshots[split]:
            old = by_id[example['example_id']]
            if any(old[key] != value for key, value in example.items()):
                raise ValueError('Saved prediction and input snapshot differ')
            reproduced = model.generate(tokenizer.encode(example['prompt'], bos=True, strict=True), max_new_tokens=48)
            text = tokenizer.decode(reproduced['token_ids'])
            if text != old['prediction'] or reproduced['stop_reason'] != old['stop_reason']:
                raise RuntimeError('Saved free generation was not reproduced; stop before interpretation')
            row = {**example, 'saved_prediction': text, 'saved_stop_reason': old['stop_reason'],
                   **inspect_letter(model, tokenizer, example['prompt'])}
            # Enables checking whether the forced prefix actually matches generated text.
            row['free_generation_has_shared_prefix'] = text.startswith(PREFIX)
            rows.append(row)
    if digest(checkpoint_path) != hashes[str(checkpoint_path)]:
        raise RuntimeError('Checkpoint file changed during inspection')
    selected = sorted([r for r in rows if r['split'] == 'validation' and r['group_id'] == 'player_910000000'],
                      key=lambda r: r['answer'])
    if len(selected) != 3:
        raise ValueError('Expected the previously inspected validation triplet')
    report = {
        'method': 'Next-token probabilities conditioned on prompt plus fixed Testland-space prefix; model.eval, no gradients or updates.',
        'probability_definition': 'Softmax over the full vocabulary, not renormalized over A/B/C. Other-token mass is retained. Greedy winner suppresses PAD/BOS/UNK as in generation.',
        'forced_prefix': PREFIX, 'torch_version': torch.__version__, 'device': 'cpu', 'threads': 2,
        'source_hashes': hashes, 'all_saved_generations_reproduced': True, 'checkpoint_file_unchanged': True,
        'summary_B': summarize(rows), 'selected_validation_triplet': selected, 'all_examples': rows,
        'limitation': 'Conditional next-character probabilities, not whole-answer probabilities or calibrated confidence. Explains a local decoding choice, not the training mechanism or future performance.',
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('Selected validation triplet; probabilities shown as percentages over the full vocabulary:')
    for r in selected:
        print(json.dumps({'cell': r['answer'], 'saved_prediction': r['saved_prediction'],
                          'P_A_percent': 100*r['p_A'], 'P_B_percent': 100*r['p_B'],
                          'P_C_percent': 100*r['p_C'], 'P_other_percent': 100*r['p_other_tokens'],
                          'C_minus_B_probability_points': r['C_minus_B_probability_points'],
                          'next_letter': r['greedy_next_token']}), flush=True)
    print('B examples across both splits:')
    print(json.dumps(report['summary_B'], indent=2), flush=True)
    print(f'PASS: reproduced all 54 saved generations; no training. Evidence saved to {args.out}', flush=True)


if __name__ == '__main__':
    main()
