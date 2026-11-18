"""Test the first nationality-answer token at several absolute position offsets."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from src.modeling.input_pipeline import CharacterTokenizer
from src.modeling.prepare_balanced_nationality import ROOT, read_jsonl, sha256, validate_dataset
from src.modeling.probe_nationality_position_shift import shifted_positions
from src.modeling.transformer import ModelConfig, RecallTransformer

OFFSETS = (0, 1, 5, 10, 69)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


@torch.inference_mode()
def first_token(model, tokenizer, ids, expected_id):
    logits = model(torch.tensor([ids], dtype=torch.long))['logits'][0, -1].clone()
    logits[[tokenizer.pad_id, tokenizer.bos_id, tokenizer.unk_id]] = -torch.inf
    picked = int(logits.argmax())
    return {
        'picked_token_id': picked,
        'picked_token': tokenizer.SPECIAL[picked] if picked < len(tokenizer.SPECIAL) else tokenizer.decode([picked]),
        'expected_probability': float(logits.softmax(dim=-1)[expected_id]),
        'correct': picked == expected_id,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT / 'checkpoints/balanced_nationality_run2')
    parser.add_argument('--shift', type=Path, default=ROOT / 'experiments/results/nationality_position_shift_run2.json')
    parser.add_argument('--coverage', type=Path, default=ROOT / 'experiments/results/nationality_position_coverage_run2.json')
    parser.add_argument('--out', type=Path, default=ROOT / 'experiments/results/nationality_first_token_offsets_run2.json')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a new --out file to preserve prior evidence')

    filenames = ('config.json', 'model.pth', 'tokenizer.json', 'train_examples.jsonl',
                 'validation_examples.jsonl', 'predictions_after.jsonl')
    hashes = {name: sha256(args.run / name) for name in filenames}
    shift_hash, coverage_hash = sha256(args.shift), sha256(args.coverage)
    shift, coverage = read_json(args.shift), read_json(args.coverage)
    if hashes != shift['source_sha256'] or shift['offset'] != OFFSETS[-1]:
        raise ValueError('Inputs do not match the saved +69 comparison')
    if shift_hash not in coverage['source_sha256'].values():
        raise ValueError('Coverage audit does not reference this saved shift comparison')
    config = read_json(args.run / 'config.json')
    if config['steps'] != 3000 or config['generation']['method'] != 'greedy':
        raise ValueError('Expected the saved 3,000-update greedy run')

    tokenizer = CharacterTokenizer.load(args.run / 'tokenizer.json')
    snapshots = {s: read_jsonl(args.run / f'{s}_examples.jsonl') for s in ('train', 'validation')}
    validate_dataset(snapshots, tokenizer, set())
    rows = snapshots['validation']
    prompts = [tokenizer.encode(row['prompt'], bos=True, strict=True) for row in rows]
    prompt_length = coverage['training']['prompt_tokens']
    train_range = coverage['training']['input_positions_zero_based']
    if prompt_length != 162 or {len(ids) for ids in prompts} != {prompt_length} or train_range != [0, 171]:
        raise ValueError('Expected the established 162-token prompts and training positions 0..171')
    expected_ids = {tokenizer.encode(row['answer'], strict=True)[0] for row in rows}
    expected_id = tokenizer.encode('T', strict=True)[0]
    if expected_ids != {expected_id}:
        raise ValueError('Every expected answer must start with T')

    anchors = {p['original']['example_id']: p for p in shift['paired_predictions']}
    if len(shift['paired_predictions']) != len(rows) or set(anchors) != {r['example_id'] for r in rows}:
        raise ValueError('Saved comparison does not cover the validation snapshot')
    for row in rows:
        for label in ('original', 'shifted'):
            saved = anchors[row['example_id']][label]
            if any(saved.get(key) != value for key, value in row.items()):
                raise ValueError('Saved comparison and validation prompt differ')

    torch.set_num_threads(config['threads'])
    torch.use_deterministic_algorithms(config['deterministic_algorithms'])
    checkpoint = torch.load(args.run / 'model.pth', map_location='cpu', weights_only=True)
    if checkpoint['steps'] != 3000 or checkpoint['model_config'] != config['model']:
        raise ValueError('Checkpoint does not match the saved configuration')
    model = RecallTransformer(ModelConfig(**checkpoint['model_config'])).eval()
    model.load_state_dict(checkpoint['state_dict'])

    results = []
    for offset in OFFSETS:
        last_position = offset + prompt_length - 1
        with shifted_positions(model, offset):
            outputs = [first_token(model, tokenizer, ids, expected_id) for ids in prompts]
        if offset in (0, OFFSETS[-1]):
            label = 'original' if offset == 0 else 'shifted'
            for row, output in zip(rows, outputs):
                saved_first_id = anchors[row['example_id']][label]['generated_token_ids'][0]
                if output['picked_token_id'] != saved_first_id:
                    raise RuntimeError(f"First token differs from saved offset +{offset} for {row['example_id']}")
            print(f'PASS: offset +{offset} reproduced all {len(rows)} saved first tokens.', flush=True)
        probabilities = [x['expected_probability'] for x in outputs]
        results.append({
            'offset': offset,
            'prompt_position_range': [offset, last_position],
            'first_token_prediction_position': last_position,
            'all_prompt_positions_seen_in_training': train_range[0] <= offset and last_position <= train_range[1],
            'correct': sum(x['correct'] for x in outputs), 'total': len(outputs),
            'mean_p_T': sum(probabilities) / len(probabilities),
            'p_T_range': [min(probabilities), max(probabilities)],
            'picked_token_counts': dict(Counter(x['picked_token'] for x in outputs)),
            'examples': [{'example_id': row['example_id'], **output} for row, output in zip(rows, outputs)],
        })

    if (sha256(args.shift) != shift_hash or sha256(args.coverage) != coverage_hash
            or any(sha256(args.run / name) != value for name, value in hashes.items())):
        raise RuntimeError('A source artifact changed during this probe')
    report = {
        'source_sha256': hashes, 'shift_report_sha256': shift_hash, 'coverage_report_sha256': coverage_hash,
        'probe_sha256': sha256(Path(__file__)), 'torch_version': torch.__version__,
        'device': 'cpu', 'checkpoint_steps': 3000, 'expected_token': 'T',
        'prompt_tokens': prompt_length, 'training_positions': train_range, 'results': results,
        'method': 'Same prompt IDs at each offset; one model forward per prompt. P(T) uses the generation vocabulary after masking PAD/BOS/UNK.',
        'limitation': 'Only the first answer token is scored. Seen positions need not have seen the same token or served the same role during training.',
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2)

    print('FIRST-TOKEN POSITION SWEEP')
    print(f'Same {len(rows)} prompts, {prompt_length} tokens each; training positions 0..171; expected first token: T.')
    for result in results:
        lo, hi = result['prompt_position_range']
        coverage_label = 'inside train range' if result['all_prompt_positions_seen_in_training'] else 'extends beyond train range'
        print(f"+{result['offset']:2}: positions {lo}..{hi} ({coverage_label}); "
              f"T {result['correct']}/{result['total']}; mean P(T) {result['mean_p_T']:.2%}; "
              f"picked {json.dumps(result['picked_token_counts'], ensure_ascii=True)}")
    print(f'No training; only the first token was scored. Evidence: {args.out}', flush=True)


if __name__ == '__main__':
    main()
