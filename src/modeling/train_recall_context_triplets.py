"""Revised Stage 1: context triplets, fixed query facts, exact 2+2 batches."""

import argparse
import json
import math
import random
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import torch

from src.modeling.prepare_recall_pilot import FILES, ROOT, read_jsonl, sha256
from src.modeling.prepare_recall_context_triplets import PRESERVED, build_variant, load_original, validate_variant
from src.modeling.train_balanced_nationality import generate_predictions, write_json, write_jsonl
from src.modeling.train_recall_stage1 import score_group
from src.modeling.train_synthetic import evaluate_loss
from src.modeling.training_data import answer_example, collate_examples
from src.modeling.transformer import ModelConfig, RecallTransformer

GROUP_COUNTS = {'practice_context': 36, 'practice_query_only': 12, 'context_development': 18}


class BalancedModeSampler:
    """Two shuffled cycling queues, plus an independent batch-order shuffle."""

    def __init__(self, rows, seed):
        self.pools = {mode: [i for i, r in enumerate(rows) if r['mode'] == mode]
                      for mode in ('context', 'query_only')}
        if any(len(pool) < 2 or len(pool) % 2 for pool in self.pools.values()):
            raise ValueError('Each mode needs a positive even number of at least two examples')
        if sum(map(len, self.pools.values())) != len(rows):
            raise ValueError('Unexpected training mode')
        self.rng = {mode: random.Random(seed + n) for n, mode in enumerate(self.pools)}
        self.batch_rng = random.Random(seed + 2)
        self.orders = {mode: [] for mode in self.pools}
        self.cursors = {mode: 0 for mode in self.pools}
        self.exposure = Counter()

    def next_batch(self):
        batch = []
        for mode, pool in self.pools.items():
            if self.cursors[mode] == len(self.orders[mode]):
                self.orders[mode] = list(pool)
                self.rng[mode].shuffle(self.orders[mode])
                self.cursors[mode] = 0
            start = self.cursors[mode]
            batch.extend(self.orders[mode][start:start + 2])
            self.cursors[mode] += 2
        self.batch_rng.shuffle(batch)
        self.exposure.update(batch)
        return batch

    def state(self):
        return {'orders': self.orders, 'cursors': self.cursors,
                'rng_states': {mode: rng.getstate() for mode, rng in self.rng.items()},
                'batch_rng_state': self.batch_rng.getstate(), 'exposure': dict(self.exposure)}


def ready_for_stage2(evaluation):
    return all(evaluation[name]['exact_match'] == {'correct': n, 'total': n} for name, n in GROUP_COUNTS.items())


def load_variant(directory, source):
    tokenizer_path = ROOT / 'data/pilot/tokenizer.json'
    original, tokenizer = load_original(source, tokenizer_path)
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    if manifest['dataset_version'] != 'context_triplets_v2' or manifest['tokenizer_sha256'] != sha256(tokenizer_path):
        raise ValueError('Expected the context-triplet variant and its original tokenizer')
    for name in (*FILES, 'manifest.json', 'preview.txt'):
        if sha256(source / name) != manifest['source_sha256'][name]:
            raise ValueError(f'Original source changed: {name}')
    for name in (*FILES, 'preview.txt'):
        if sha256(directory / name) != manifest['output_sha256'][name]:
            raise ValueError(f'Prepared variant file changed: {name}')
    variant = {name: read_jsonl(directory / name) for name in FILES}
    if variant != build_variant(original, manifest['seed']) or validate_variant(original, variant, tokenizer) != manifest['summary']:
        raise ValueError('Variant does not reproduce its preparation')
    for name in PRESERVED:
        if sha256(directory / name) != sha256(source / name):
            raise ValueError(f'Development/recall file changed: {name}')
    # Return only practice and development rows. Recall labels are checked for
    # integrity above but are never returned to training or evaluation below.
    return variant['task_train.jsonl'], variant['context_dev.jsonl'], tokenizer, manifest


def evaluate(model, tokenizer, groups, examples, out, stage):
    scores, raw = {}, []
    print(f'EVALUATION {stage.upper()}: context 36, query-only 12, development 18', flush=True)
    for name, rows in groups.items():
        loss = evaluate_loss(model, examples[name], 4, 'cpu')
        if not math.isfinite(loss):
            raise RuntimeError(f'Non-finite loss in {name}')
        predictions = generate_predictions(model, tokenizer, rows, max_new_tokens=48)
        scores[name] = {'loss': loss, **score_group(predictions, triplets=name != 'practice_query_only')}
        raw.extend(dict(r, evaluation_group=name) for r in predictions)
        print(f'{name}: {json.dumps(scores[name])}', flush=True)
    write_json(out / f'evaluation_{stage}.json', scores)
    write_jsonl(out / f'predictions_{stage}.jsonl', raw)
    return scores, raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/recall_bridge_context_triplets')
    parser.add_argument('--source', type=Path, default=ROOT / 'data/recall_bridge_pilot')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=3000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.steps < 1 or args.out.exists():
        parser.error('Positive steps and a fresh output directory are required')
    if any(args.out.resolve() == p.resolve() or p.resolve() in args.out.resolve().parents for p in (args.data, args.source)):
        parser.error('Run outputs must stay outside both dataset directories')
    tracked = {name: sha256(args.data / name) for name in (*FILES, 'preview.txt', 'manifest.json')}
    task, dev, tokenizer, manifest = load_variant(args.data, args.source)
    groups = {'practice_context': [r for r in task if r['mode'] == 'context'],
              'practice_query_only': [r for r in task if r['mode'] == 'query_only'],
              'context_development': dev}
    if {name: len(rows) for name, rows in groups.items()} != GROUP_COUNTS:
        raise ValueError('Unexpected evaluation group counts')
    groups = {name: [dict(r, example_id=f'{name}_{i:03d}') for i, r in enumerate(rows)] for name, rows in groups.items()}
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    config = ModelConfig(vocab_size=tokenizer.vocab_size, d_model=32, n_heads=4, n_layers=2,
                         feedforward_dim=128, dropout=0.1, context_length=2048)
    model = RecallTransformer(config).cpu()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    training = [answer_example(r['prompt'], r['answer'], tokenizer, config.context_length) for r in task]
    examples = {name: [answer_example(r['prompt'], r['answer'], tokenizer, config.context_length) for r in rows]
                for name, rows in groups.items()}
    sampler = BalancedModeSampler(task, args.seed)
    args.out.mkdir(parents=True, exist_ok=False)
    tokenizer.save(args.out / 'tokenizer.json')
    write_json(args.out / 'data_manifest.json', manifest)
    write_jsonl(args.out / 'task_train.jsonl', task)
    write_jsonl(args.out / 'context_dev.jsonl', dev)
    write_json(args.out / 'config.json', {
        'stage': 'context-triplet Stage 1 only', 'dataset_version': manifest['dataset_version'],
        'steps': args.steps, 'seed': args.seed, 'model': asdict(config), 'parameters': model.parameter_count,
        'lr': 0.001, 'weight_decay': 0.01, 'gradient_clip': 1.0, 'batch_size': 4,
        'sampler': 'two context plus two query-only examples every update, cycling each mode independently',
        'sampler_seeds': {'context': args.seed, 'query_only': args.seed + 1, 'batch_order': args.seed + 2},
        'device': 'cpu', 'threads': 2, 'torch_version': torch.__version__, 'deterministic_algorithms': True,
        'generation': {'method': 'greedy', 'max_new_tokens': 48, 'requires_eos': True},
        'dataset': str(args.data), 'source_dataset': str(args.source), 'dataset_sha256': tracked,
        'optimizer_input_file': 'task_train.jsonl', 'group_counts': GROUP_COUNTS,
        'code_sha256': {name: sha256(ROOT / 'src/modeling' / name) for name in
                        ('train_recall_context_triplets.py', 'prepare_recall_context_triplets.py', 'prepare_recall_pilot.py',
                         'train_recall_stage1.py', 'train_balanced_nationality.py', 'train_synthetic.py',
                         'transformer.py', 'training_data.py', 'input_pipeline.py')},
        'readiness_rule': '36/36 context, 12/12 query-only, 18/18 development. No automatic Stage 2.',
        'limitation': 'Data design and batching differ from original Stage 1; this is not a single-factor comparison.',
    })
    torch.save({'model_config': asdict(config), 'state_dict': model.state_dict()}, args.out / 'initial_model.pth')
    started = time.perf_counter()
    print(f'Fresh Stage 1 model: {model.parameter_count} parameters; batch 2 context + 2 query-only.', flush=True)
    before, _ = evaluate(model, tokenizer, groups, examples, args.out, 'before')
    with (args.out / 'metrics.jsonl').open('w', encoding='utf-8') as handle:
        for step in range(1, args.steps + 1):
            indices = sampler.next_batch()
            counts = Counter(task[i]['mode'] for i in indices)
            if counts != {'context': 2, 'query_only': 2}:
                raise RuntimeError('Batch is not mode-balanced')
            batch = collate_examples([training[i] for i in indices])
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch)['loss']
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            entry = {'step': step, 'batch_loss': float(loss.detach()), 'gradient_norm': float(norm),
                     'context_count': 2, 'query_only_count': 2, 'training_row_indices': indices,
                     'elapsed_seconds': time.perf_counter() - started}
            handle.write(json.dumps(entry) + '\n')
            handle.flush()
            if step == 1 or step % 500 == 0 or step == args.steps:
                print(json.dumps(entry), flush=True)
    after, predictions = evaluate(model, tokenizer, groups, examples, args.out, 'after')
    passed = ready_for_stage2(after)
    mode_exposure = {mode: sum(n for i, n in sampler.exposure.items() if task[i]['mode'] == mode)
                     for mode in ('context', 'query_only')}
    if mode_exposure != {'context': 2 * args.steps, 'query_only': 2 * args.steps}:
        raise RuntimeError('Cumulative mode exposure is inconsistent')
    write_json(args.out / 'sampling_summary.json', {
        'total_by_mode': mode_exposure,
        'per_training_row': [{'row_index': i, 'mode': task[i]['mode'], 'player_id': task[i]['player_id'],
                              'answer': task[i]['answer'], 'times_sampled': sampler.exposure[i]} for i in range(len(task))],
    })
    torch.save({'stage': 1, 'dataset_version': manifest['dataset_version'], 'model_config': asdict(config),
                'state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(),
                'steps': args.steps, 'torch_rng_state': torch.get_rng_state(),
                'sampler_state': sampler.state(), 'stage1_gate_passed': passed}, args.out / 'model.pth')
    saved = torch.load(args.out / 'model.pth', map_location='cpu', weights_only=True)
    restored = RecallTransformer(ModelConfig(**saved['model_config'])).eval()
    restored.load_state_dict(saved['state_dict'])
    model.eval()
    with torch.no_grad():
        check = collate_examples(training[:1])
        torch.testing.assert_close(model(**check)['logits'], restored(**check)['logits'], rtol=0, atol=0)
    reloaded = [dict(r, evaluation_group=name) for name, rows in groups.items()
                for r in generate_predictions(restored, tokenizer, rows, max_new_tokens=48)]
    if reloaded != predictions:
        raise RuntimeError('Reloaded predictions differ')
    if any(sha256(args.data / name) != digest for name, digest in tracked.items()):
        raise RuntimeError('Prepared data changed during training')
    summary = {'before': before, 'after': after, 'stage1_gate_passed': passed, 'steps': args.steps,
               'sampling_totals': mode_exposure, 'checkpoint_reload_verified': True,
               'elapsed_seconds': time.perf_counter() - started,
               'limitation': 'Revised practice data and mode-balanced batching. No corpus training or recall scoring performed.'}
    write_json(args.out / 'summary.json', summary)
    print('CONTEXT-TRIPLET STAGE 1 FINAL SUMMARY', flush=True)
    for name, result in after.items():
        match = result['exact_match']
        print(f"{name}: {match['correct']}/{match['total']}; loss {result['loss']:.6f}; "
              f"classes {json.dumps(result['by_class'])}; stops {result['stop_reasons']}; "
              f"triplets {result.get('complete_triplets', 'not applicable')}", flush=True)
    print(f'Sampling totals: {mode_exposure}', flush=True)
    print(f'Stage 1 gate: {"PASS" if passed else "NOT PASSED — review before proceeding"}', flush=True)
    print('PASS: checkpoint reload reproduces logits and all 66 final predictions.', flush=True)
    print(f'Stopped after Stage 1. No Stage 2 executed. Results: {args.out}', flush=True)


if __name__ == '__main__':
    main()
