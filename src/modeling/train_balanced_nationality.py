"""Train/evaluate the balanced nationality task from scratch on CPU."""

import argparse
import json
import math
import random
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import torch

from src.modeling.input_pipeline import CharacterTokenizer
from src.modeling.prepare_balanced_nationality import (
    ROOT, VALUES, read_jsonl, sha256, validate_dataset,
)
from src.modeling.train_synthetic import evaluate_loss
from src.modeling.training_data import answer_example, collate_examples
from src.modeling.transformer import ModelConfig, RecallTransformer


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding='utf-8')


def write_jsonl(path, rows):
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')


def load_verified_data(directory, tokenizer_path):
    manifest_path = directory / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if sha256(tokenizer_path) != manifest['tokenizer_sha256']:
        raise ValueError('Tokenizer differs from the data preparation tokenizer')
    for name in ('train.jsonl', 'validation.jsonl', 'preview.txt'):
        if sha256(directory / name) != manifest['output_hashes'][name]:
            raise ValueError(f'Data file changed since preparation: {name}')
    excluded = set()
    for relative_path, expected in manifest['source_hashes'].items():
        path = ROOT / relative_path
        if sha256(path) != expected:
            raise ValueError(f'Exclusion source changed: {relative_path}')
        with path.open(encoding='utf-8') as handle:
            for line in handle:
                excluded.add(json.loads(line)['Player ID'])
    tokenizer = CharacterTokenizer.load(tokenizer_path)
    rows = {split: read_jsonl(directory / f'{split}.jsonl') for split in ('train', 'validation')}
    data_summary = validate_dataset(rows, tokenizer, excluded)
    if data_summary != manifest['summary']:
        raise ValueError('Data counts/checks differ from the preparation manifest')
    return rows, tokenizer, data_summary


def generate_predictions(model, tokenizer, rows, max_new_tokens=48):
    predictions = []
    for row in rows:
        # Expected answers are never appended to a generation prompt.
        result = model.generate(
            tokenizer.encode(row['prompt'], bos=True, strict=True),
            max_new_tokens=max_new_tokens,
        )
        answer = tokenizer.decode(result['token_ids'])
        predictions.append({**row, 'prediction': answer, 'generated_token_ids': result['token_ids'],
                            'stop_reason': result['stop_reason'],
                            'correct': answer == row['answer'] and result['stop_reason'] == 'eos'})
    return predictions


def score_predictions(predictions):
    if not predictions:
        raise ValueError('Cannot score an empty prediction set')
    seen = set()
    groups = defaultdict(list)
    for row in predictions:
        if row['example_id'] in seen or row['answer'] not in VALUES:
            raise ValueError('Duplicate example or invalid target')
        seen.add(row['example_id'])
        groups[row['group_id']].append(row)
    def correct(row):
        return row['prediction'] == row['answer'] and row['stop_reason'] == 'eos'
    def counts(rows):
        n = sum(correct(row) for row in rows)
        return {'correct': n, 'total': len(rows), 'accuracy_percent': 100 * n / len(rows)}
    for group in groups.values():
        if Counter(row['answer'] for row in group) != Counter(VALUES):
            raise ValueError('Scoring requires complete A/B/C triplets')
    complete = sum(all(correct(row) for row in group) for group in groups.values())
    return {
        'exact_match': counts(predictions),
        'by_class': {value: counts([r for r in predictions if r['answer'] == value]) for value in VALUES},
        'complete_triplets': {'correct': complete, 'total': len(groups)},
        'stop_reasons': dict(Counter(row['stop_reason'] for row in predictions)),
        'always_C_reference': {
            'correct': sum(row['answer'] == 'Testland C' for row in predictions),
            'total': len(predictions), 'accuracy_percent': 100 / 3,
            'complete_triplets': 0,
        },
    }


def evaluate_stage(model, tokenizer, rows, examples, batch_size, out, stage):
    summary = {}
    all_predictions = []
    print(f'Evaluating {stage}: all 36 train and 18 validation prompts...', flush=True)
    for split in ('train', 'validation'):
        loss = evaluate_loss(model, examples[split], batch_size, 'cpu')
        if not math.isfinite(loss):
            raise RuntimeError(f'Non-finite {split} evaluation loss')
        predictions = generate_predictions(model, tokenizer, rows[split])
        all_predictions.extend(predictions)
        summary[split] = {'loss': loss, **score_predictions(predictions)}
        print(f'{stage} {split}: ' + json.dumps(summary[split]), flush=True)
    write_jsonl(out / f'predictions_{stage}.jsonl', all_predictions)
    write_json(out / f'evaluation_{stage}.json', summary)
    return summary, all_predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/balanced_nationality')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('steps must be positive')
    if args.out.exists():
        parser.error('Use a new --out directory; existing results are never overwritten')
    if args.out.resolve() == args.data.resolve() or args.data.resolve() in args.out.resolve().parents:
        parser.error('Store runs separately from the prepared dataset')
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    sampler = random.Random(args.seed)
    tokenizer_path = ROOT / 'data/pilot/tokenizer.json'
    rows, tokenizer, data_summary = load_verified_data(args.data, tokenizer_path)
    config = ModelConfig(vocab_size=tokenizer.vocab_size, d_model=32, n_layers=2,
                         n_heads=4, feedforward_dim=128, context_length=2048, dropout=0.1)
    model = RecallTransformer(config).cpu()
    batch_size = 4
    examples = {split: [answer_example(r['prompt'], r['answer'], tokenizer, config.context_length)
                        for r in values] for split, values in rows.items()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    args.out.mkdir(parents=True, exist_ok=False)
    tokenizer.save(args.out / 'tokenizer.json')
    write_json(args.out / 'data_manifest.json', json.loads((args.data / 'manifest.json').read_text(encoding='utf-8')))
    for split in rows:
        write_jsonl(args.out / f'{split}_examples.jsonl', rows[split])
    manifest = {
        'task': 'Balanced nationality-only context-reading development diagnostic',
        'steps': args.steps, 'seed': args.seed, 'batch_size': batch_size,
        'learning_rate': 0.001, 'weight_decay': 0.01, 'gradient_clip': 1.0,
        'model': asdict(config), 'parameters': model.parameter_count,
        'device': 'cpu', 'threads': 2, 'torch_version': torch.__version__,
        'initialization': 'fresh random weights; no checkpoint loaded',
        'deterministic_algorithms': True,
        'generation': {'method': 'greedy', 'max_new_tokens': 48, 'requires_eos': True},
        'data_directory': str(args.data), 'data_summary': data_summary,
        'input_hashes': {name: sha256(args.data / name) for name in ('manifest.json', 'train.jsonl', 'validation.jsonl')},
        'code_hashes': {name: sha256(ROOT / 'src/modeling' / name) for name in
                        ('train_balanced_nationality.py', 'transformer.py', 'training_data.py', 'input_pipeline.py',
                         'prepare_balanced_nationality.py', 'train_synthetic.py')},
    }
    write_json(args.out / 'config.json', manifest)
    torch.save({'model_config': asdict(config), 'state_dict': model.state_dict()}, args.out / 'initial_model.pth')
    print(f'Train: {len(rows["train"])} | Validation: {len(rows["validation"])} | Parameters: {model.parameter_count}', flush=True)
    started = time.perf_counter()
    before, _ = evaluate_stage(model, tokenizer, rows, examples, batch_size, args.out, 'before')
    order, offset = [], 0
    with (args.out / 'metrics.jsonl').open('w', encoding='utf-8') as metrics:
        for step in range(1, args.steps + 1):
            if offset >= len(order):
                order = list(range(len(examples['train'])))
                sampler.shuffle(order)
                offset = 0
            indices = order[offset:offset + batch_size]
            offset += len(indices)
            batch = collate_examples([examples['train'][i] for i in indices])
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch)['loss']
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            entry = {'step': step, 'batch_loss': float(loss.detach()), 'gradient_norm': float(norm),
                     'elapsed_seconds': time.perf_counter() - started}
            metrics.write(json.dumps(entry) + '\n')
            metrics.flush()
            if step == 1 or step % 100 == 0 or step == args.steps:
                print(json.dumps(entry), flush=True)
    after, final_predictions = evaluate_stage(model, tokenizer, rows, examples, batch_size, args.out, 'after')
    checkpoint = {
        'model_config': asdict(config), 'state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(), 'steps': args.steps,
        'torch_rng_state': torch.get_rng_state(), 'sampler_rng_state': sampler.getstate(),
        'sampler_order': order, 'sampler_offset': offset,
    }
    torch.save(checkpoint, args.out / 'model.pth')
    saved = torch.load(args.out / 'model.pth', map_location='cpu', weights_only=True)
    restored = RecallTransformer(ModelConfig(**saved['model_config'])).eval()
    restored.load_state_dict(saved['state_dict'])
    model.eval()
    check = collate_examples(examples['train'][:1])
    with torch.no_grad():
        torch.testing.assert_close(model(**check)['logits'], restored(**check)['logits'], rtol=0, atol=0)
    reloaded_predictions = []
    for split in ('train', 'validation'):
        reloaded_predictions.extend(generate_predictions(restored, tokenizer, rows[split]))
    if reloaded_predictions != final_predictions:
        raise RuntimeError('Checkpoint reload predictions differ')
    summary = {
        'before': before, 'after': after, 'steps': args.steps,
        'elapsed_seconds': time.perf_counter() - started,
        'checkpoint_logits_match': True, 'checkpoint_all_predictions_match': True,
        'limitation': 'Small one-field, one-format development task. Related triplets are not independent players. Does not establish full-record extraction, query-only recall or representation superiority.',
    }
    write_json(args.out / 'summary.json', summary)
    print('FINAL SUMMARY', flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print('PASS: checkpoint reload reproduces logits and all 54 final predictions.', flush=True)
    print(f'Results saved in {args.out}. No claim of successful learning follows from PASS alone.', flush=True)


if __name__ == '__main__':
    main()
