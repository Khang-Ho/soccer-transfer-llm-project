"""Isolate the last prompt position in the nationality EOS diagnostic."""

import argparse
import json
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import torch

from src.modeling.input_pipeline import CharacterTokenizer
from src.modeling.prepare_balanced_nationality import ROOT, read_jsonl, sha256
from src.modeling.probe_nationality_first_token_offsets import read_json
from src.modeling.transformer import ModelConfig, RecallTransformer

PROMPT_LENGTH = 162
CONDITIONS = {
    'original': (0, 161),
    'shift_plus_10': (10, 171),
    'only_last_to_171': (0, 171),
    'shift_then_last_to_161': (10, 161),
}


@contextmanager
def use_positions(model, indices):
    """Replace only the embedding lookup indices for one unpadded prompt."""
    if len(indices) != PROMPT_LENGTH or min(indices) < 0 or max(indices) >= model.position_embedding.num_embeddings:
        raise ValueError('Invalid position indices')

    def replace_indices(_module, args):
        (current,) = args
        if current.ndim != 1 or current.numel() != len(indices):
            raise ValueError('Expected one position index per original prompt token')
        return (current.new_tensor(indices),)

    handle = model.position_embedding.register_forward_pre_hook(replace_indices)
    try:
        yield
    finally:
        handle.remove()


@torch.inference_mode()
def inspect_token(model, tokenizer, prompt_ids, t_id):
    logits = model(torch.tensor([prompt_ids], dtype=torch.long))['logits'][0, -1].clone()
    if not torch.isfinite(logits).all():
        raise ValueError('Non-finite next-token scores')
    logits[[tokenizer.pad_id, tokenizer.bos_id, tokenizer.unk_id]] = -torch.inf
    probs = logits.softmax(dim=-1)
    winner = int(logits.argmax())
    picked = tokenizer.SPECIAL[winner] if winner < len(tokenizer.SPECIAL) else tokenizer.decode([winner])
    return {'picked_token_id': winner, 'picked_token': picked,
            'p_T': float(probs[t_id]), 'p_EOS': float(probs[tokenizer.eos_id])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT / 'checkpoints/balanced_nationality_run2')
    parser.add_argument('--prior', type=Path, default=ROOT / 'experiments/results/nationality_first_token_offsets_run2.json')
    parser.add_argument('--out', type=Path, default=ROOT / 'experiments/results/nationality_last_position_run2.json')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Use a new --out file to preserve prior evidence')

    prior_hash = sha256(args.prior)
    prior = read_json(args.prior)
    names = ('config.json', 'model.pth', 'tokenizer.json', 'train_examples.jsonl',
             'validation_examples.jsonl', 'predictions_after.jsonl')
    hashes = {name: sha256(args.run / name) for name in names}
    if (hashes != prior['source_sha256'] or prior['prompt_tokens'] != PROMPT_LENGTH
            or prior['training_positions'] != [0, 171] or prior['expected_token'] != 'T'):
        raise ValueError('Expected unchanged inputs from the first-token position sweep')
    config = read_json(args.run / 'config.json')
    if config['steps'] != 3000 or config['generation']['method'] != 'greedy':
        raise ValueError('Expected the saved 3,000-update greedy run')

    tokenizer = CharacterTokenizer.load(args.run / 'tokenizer.json')
    rows = read_jsonl(args.run / 'validation_examples.jsonl')
    ids = {r['example_id'] for r in rows}
    prompts = [(r['example_id'], tokenizer.encode(r['prompt'], bos=True, strict=True)) for r in rows]
    t_id = tokenizer.encode('T', strict=True)[0]
    if (len(rows) != 18 or len(ids) != 18 or {len(p) for _, p in prompts} != {PROMPT_LENGTH}
            or {tokenizer.encode(r['answer'], strict=True)[0] for r in rows} != {t_id}):
        raise ValueError('Expected 18 distinct 162-token prompts with answers beginning in T')
    anchors = {}
    for offset in (0, 10):
        matches = [entry for entry in prior['results'] if entry['offset'] == offset]
        if len(matches) != 1:
            raise ValueError(f'Missing unique saved offset +{offset}')
        examples = matches[0]['examples']
        anchors[offset] = {r['example_id']: r['picked_token_id'] for r in examples}
        if len(examples) != 18 or set(anchors[offset]) != ids:
            raise ValueError('Prior sweep must cover the same 18 examples')

    torch.set_num_threads(config['threads'])
    torch.use_deterministic_algorithms(config['deterministic_algorithms'])
    checkpoint = torch.load(args.run / 'model.pth', map_location='cpu', weights_only=True)
    if checkpoint['steps'] != 3000 or checkpoint['model_config'] != config['model']:
        raise ValueError('Checkpoint does not match the saved configuration')
    model = RecallTransformer(ModelConfig(**checkpoint['model_config'])).eval()
    model.load_state_dict(checkpoint['state_dict'])

    results = {}
    for label, (offset, final_position) in CONDITIONS.items():
        indices = [*range(offset, offset + PROMPT_LENGTH - 1), final_position]
        with use_positions(model, indices):
            examples = [{'example_id': example_id, **inspect_token(model, tokenizer, prompt, t_id)}
                        for example_id, prompt in prompts]
        if label in ('original', 'shift_plus_10'):
            if any(r['picked_token_id'] != anchors[offset][r['example_id']] for r in examples):
                raise RuntimeError(f'{label} did not reproduce all 18 saved first tokens')
            print(f'PASS: {label} reproduced all 18 saved first tokens.', flush=True)
        results[label] = {
            'position_indices': indices, 'last_position': final_position,
            'T_count': sum(r['picked_token_id'] == t_id for r in examples),
            'EOS_count': sum(r['picked_token_id'] == tokenizer.eos_id for r in examples),
            'mean_p_T': sum(r['p_T'] for r in examples) / len(examples),
            'mean_p_EOS': sum(r['p_EOS'] for r in examples) / len(examples),
            'picked_token_counts': dict(Counter(r['picked_token'] for r in examples)),
            'examples': examples,
        }

    if sha256(args.prior) != prior_hash or any(sha256(args.run / name) != digest for name, digest in hashes.items()):
        raise RuntimeError('A source artifact changed during the probe')
    report = {
        'checkpoint_steps': 3000, 'prompt_tokens': PROMPT_LENGTH, 'examples_per_condition': len(rows),
        'training_positions': prior['training_positions'], 'source_sha256': hashes,
        'prior_report_sha256': prior_hash, 'probe_sha256': sha256(Path(__file__)),
        'torch_version': torch.__version__, 'device': 'cpu', 'results': results,
        'method': 'Change only absolute position-embedding lookup indices. Token IDs and causal order are unchanged. Probabilities suppress PAD/BOS/UNK as in greedy generation.',
        'limitation': 'Only the first answer token is scored. The hybrid conditions deliberately introduce a position gap or a position repeated out of order. This test does not explain the +69 or expanded-table failures.',
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2)

    print('LAST-POSITION EOS DIAGNOSTIC')
    print('Same checkpoint; same 18 prompts (162 tokens each). Only the first token is scored.')
    for label, result in results.items():
        indices = result['position_indices']
        print(f"{label}: earlier {indices[0]}..{indices[-2]}, last {indices[-1]}; "
              f"T {result['T_count']}/18, EOS {result['EOS_count']}/18; "
              f"mean P(T) {result['mean_p_T']:.2%}, mean P(EOS) {result['mean_p_EOS']:.2%}; "
              f"picked {json.dumps(result['picked_token_counts'])}")
    print(f'No training. Evidence saved to {args.out}')


if __name__ == '__main__':
    main()
