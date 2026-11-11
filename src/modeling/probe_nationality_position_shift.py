"""Shift only absolute position indices for the original nationality prompts."""

import argparse
import json
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import torch

from src.modeling.input_pipeline import CharacterTokenizer
from src.modeling.prepare_balanced_nationality import ROOT, read_jsonl, sha256, validate_dataset
from src.modeling.probe_expanded_nationality_table import assert_original_reproduced
from src.modeling.train_balanced_nationality import generate_predictions, score_predictions
from src.modeling.transformer import ModelConfig, RecallTransformer


@contextmanager
def shifted_positions(model, offset):
    """Offset the position-embedding lookup without touching tokens or weights."""
    if offset < 0:
        raise ValueError('Position offset must be nonnegative')

    def shift_indices(embedding, args):
        (positions,) = args
        shifted = positions + offset
        if int(shifted.max()) >= embedding.num_embeddings:
            raise ValueError('Position offset exceeds the embedding table')
        return (shifted,)

    handle = model.position_embedding.register_forward_pre_hook(shift_indices)
    try:
        yield
    finally:
        handle.remove()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT / 'checkpoints/balanced_nationality_run2')
    parser.add_argument('--prior', type=Path, default=ROOT / 'experiments/results/matched_nationality_control_run2.json')
    parser.add_argument('--out', type=Path, default=ROOT / 'experiments/results/nationality_position_shift_run2.json')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a new --out file to preserve prior evidence')

    prior_hash = sha256(args.prior)
    prior = json.loads(args.prior.read_text(encoding='utf-8'))
    names = ('config.json', 'model.pth', 'tokenizer.json', 'train_examples.jsonl',
             'validation_examples.jsonl', 'predictions_after.jsonl')
    hashes = {name: sha256(args.run / name) for name in names}
    if hashes != prior['source_sha256']:
        raise ValueError('Source files differ from the saved matched-control comparison')
    config = json.loads((args.run / 'config.json').read_text(encoding='utf-8'))
    generation = config['generation']
    if config['steps'] != 3000 or generation != {'method': 'greedy', 'max_new_tokens': 48, 'requires_eos': True}:
        raise ValueError('Expected the 3,000-update run with its original decoding settings')

    tokenizer = CharacterTokenizer.load(args.run / 'tokenizer.json')
    snapshots = {s: read_jsonl(args.run / f'{s}_examples.jsonl') for s in ('train', 'validation')}
    validate_dataset(snapshots, tokenizer, set())
    rows = snapshots['validation']
    lengths = {len(tokenizer.encode(row['prompt'], bos=True, strict=True)) for row in rows}
    if (lengths != {162} or prior['input_tokens']['original'] != {'min': 162, 'max': 162}
            or prior['input_tokens']['expanded'] != {'min': 231, 'max': 231}):
        raise ValueError('Expected the saved comparison of 162-token and 231-token inputs')
    prompt_length = 162
    offset = 231 - prompt_length

    checkpoint = torch.load(args.run / 'model.pth', map_location='cpu', weights_only=True)
    if checkpoint['steps'] != 3000 or checkpoint['model_config'] != config['model']:
        raise ValueError('Checkpoint does not match the saved 3,000-update configuration')
    torch.set_num_threads(config['threads'])
    torch.use_deterministic_algorithms(config['deterministic_algorithms'])
    model = RecallTransformer(ModelConfig(**checkpoint['model_config'])).eval()
    model.load_state_dict(checkpoint['state_dict'])
    if offset + prompt_length + generation['max_new_tokens'] > model.position_embedding.num_embeddings:
        raise ValueError('Shifted prompts and generation budget exceed the position table')

    print('Evaluating the original 18 prompts with position offset 0...', flush=True)
    with shifted_positions(model, 0):
        original = generate_predictions(model, tokenizer, rows, generation['max_new_tokens'])
    assert_original_reproduced(original, read_jsonl(args.run / 'predictions_after.jsonl'))
    print('PASS: reproduced all 18 original validation outputs.', flush=True)
    print(f'Evaluating identical prompts with position offset +{offset}...', flush=True)
    with shifted_positions(model, offset):
        shifted = generate_predictions(model, tokenizer, rows, generation['max_new_tokens'])

    if sha256(args.prior) != prior_hash or any(sha256(args.run / n) != hashes[n] for n in names):
        raise RuntimeError('A source file changed during the probe')

    scores = {'original': score_predictions(original), 'shifted': score_predictions(shifted)}
    transitions = {
        'correct_to_wrong': sum(a['correct'] and not b['correct'] for a, b in zip(original, shifted)),
        'wrong_to_correct': sum(not a['correct'] and b['correct'] for a, b in zip(original, shifted)),
        'changed_output': sum((a['prediction'], a['stop_reason']) != (b['prediction'], b['stop_reason'])
                              for a, b in zip(original, shifted)),
    }
    shifted_counts = Counter(r['prediction'] for r in shifted)
    report = {
        'run': str(args.run), 'prior_comparison': str(args.prior), 'prior_comparison_sha256': prior_hash,
        'source_sha256': hashes, 'probe_sha256': sha256(Path(__file__)), 'device': 'cpu',
        'torch_version': torch.__version__, 'decoding': generation,
        'prompt_tokens_per_condition': prompt_length, 'offset': offset,
        'prompt_position_ranges_zero_based': {'original': [0, prompt_length - 1],
                                              'shifted': [offset, offset + prompt_length - 1]},
        'first_completion_token_position_zero_based': {'original': prompt_length,
                                                       'shifted': offset + prompt_length},
        'original_outputs_reproduced': True, 'source_files_unchanged': True,
        'scores': scores, 'original_to_shifted': transitions, 'shifted_output_counts': dict(shifted_counts),
        'paired_predictions': [{'original': a, 'shifted': b} for a, b in zip(original, shifted)],
        'limitation': 'Uniform position shift changes all absolute indices, including BOS and generated tokens, while holding prompt IDs and causal order fixed. It does not recreate the nonuniform position changes of an expanded table or isolate a particular position.',
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2)

    print('POSITION SHIFT SUMMARY', flush=True)
    print(f'Identical input tokens per prompt: {prompt_length}')
    print(f'Prompt positions (zero-based): 0..{prompt_length - 1} -> {offset}..{offset + prompt_length - 1}')
    print(f'First answer token position: {prompt_length} -> {offset + prompt_length}')
    for label, score in scores.items():
        exact, groups = score['exact_match'], score['complete_triplets']
        classes = ', '.join(f"{name}: {value['correct']}/{value['total']}" for name, value in score['by_class'].items())
        print(f"{label}: exact {exact['correct']}/{exact['total']}; "
              f"triplets {groups['correct']}/{groups['total']}; {classes}; stops {score['stop_reasons']}")
    print('Original -> shifted:', json.dumps(transitions))
    print('Most common shifted outputs:', json.dumps(shifted_counts.most_common(5)))
    print(f'No training. Paired predictions saved to {args.out}', flush=True)


if __name__ == '__main__':
    main()
