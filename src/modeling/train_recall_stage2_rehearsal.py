"""Stage 2 with record training plus a small QA-rehearsal stream."""

import argparse
import json
import random
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import torch

from src.modeling.prepare_recall_pilot import FILES, ROOT, read_jsonl, sha256
from src.modeling.train_recall_context_triplets import GROUP_COUNTS, load_variant, ready_for_stage2
from src.modeling.train_recall_stage2 import (
    evaluation_groups,
    evaluate,
    paired_changes,
    corpus_training_examples,
)
from src.modeling.train_balanced_nationality import generate_predictions, write_json, write_jsonl
from src.modeling.training_data import answer_example, collate_examples
from src.modeling.transformer import ModelConfig, RecallTransformer


class RehearsalSampler:
    """Cycle through a fixed 2-record + 1-context + 1-query batch recipe."""

    def __init__(self, corpus_rows, qa_rows, seed):
        if len(corpus_rows) != 12:
            raise ValueError('Expected twelve corpus rows')
        pools = {
            'context': [i for i, row in enumerate(qa_rows) if row['mode'] == 'context'],
            'query_only': [i for i, row in enumerate(qa_rows) if row['mode'] == 'query_only'],
        }
        if any(not pool for pool in pools.values()):
            raise ValueError('QA rehearsal needs both context and query-only rows')
        self.pools = {'corpus': list(range(len(corpus_rows))), **pools}
        self.rng = {name: random.Random(seed + offset)
                    for offset, name in enumerate(self.pools)}
        self.orders = {name: [] for name in self.pools}
        self.cursors = {name: 0 for name in self.pools}
        self.batch_rng = random.Random(seed + len(self.pools))
        self.exposure = {name: Counter() for name in self.pools}

    def _draw(self, name, count):
        order = self.orders[name]
        cursor = self.cursors[name]
        if cursor == len(order):
            order = list(self.pools[name])
            self.rng[name].shuffle(order)
            self.orders[name] = order
            cursor = 0
        if len(order) - cursor < count:
            raise RuntimeError(f'Incomplete {name} cycle; batch recipe is not divisible')
        selected = order[cursor:cursor + count]
        self.cursors[name] = cursor + count
        self.exposure[name].update(selected)
        return selected

    def next_batch(self):
        entries = [('corpus', index) for index in self._draw('corpus', 2)]
        entries += [('qa', index) for index in self._draw('context', 1)]
        entries += [('qa', index) for index in self._draw('query_only', 1)]
        self.batch_rng.shuffle(entries)
        return entries

    def totals(self):
        return {name: sum(self.exposure[name].values()) for name in self.exposure}

    def state(self):
        return {
            'orders': self.orders,
            'cursors': self.cursors,
            'rng_states': {name: rng.getstate() for name, rng in self.rng.items()},
            'batch_rng_state': self.batch_rng.getstate(),
            'exposure': {name: dict(counts) for name, counts in self.exposure.items()},
        }


def _source_inputs(stage1, data, source):
    tracked = {name: sha256(data / name) for name in (*FILES, 'preview.txt', 'manifest.json')}
    stage1_names = ('model.pth', 'tokenizer.json', 'config.json', 'summary.json',
                    'task_train.jsonl', 'context_dev.jsonl', 'predictions_after.jsonl')
    stage1_hashes = {name: sha256(stage1 / name) for name in stage1_names}
    task, dev, tokenizer, manifest = load_variant(data, source)
    settings = json.loads((stage1 / 'config.json').read_text(encoding='utf-8'))
    stage1_summary = json.loads((stage1 / 'summary.json').read_text(encoding='utf-8'))
    if (not stage1_summary['stage1_gate_passed'] or not ready_for_stage2(stage1_summary['after'])
            or settings['dataset_version'] != 'context_triplets_v2' or settings['dataset_sha256'] != tracked):
        raise ValueError('Stage 1 must have passed the gate on this exact prepared dataset')
    if settings['generation'] != {'method': 'greedy', 'max_new_tokens': 48, 'requires_eos': True}:
        raise ValueError('Unexpected Stage 1 generation protocol')
    if (read_jsonl(stage1 / 'task_train.jsonl') != task
            or read_jsonl(stage1 / 'context_dev.jsonl') != dev
            or sha256(stage1 / 'tokenizer.json') != manifest['tokenizer_sha256']):
        raise ValueError('Stage 1 snapshots/tokenizer differ from prepared data')
    checkpoint = torch.load(stage1 / 'model.pth', map_location='cpu', weights_only=True)
    if (checkpoint['stage'] != 1 or not checkpoint['stage1_gate_passed']
            or checkpoint['steps'] != settings['steps']
            or checkpoint['model_config'] != settings['model']):
        raise ValueError('Stage 1 checkpoint does not match the passed source run')
    return task, dev, tokenizer, manifest, tracked, stage1_hashes, settings, checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage1', type=Path, default=ROOT / 'checkpoints/recall_stage1_triplets_run1')
    parser.add_argument('--data', type=Path, default=ROOT / 'data/recall_bridge_context_triplets')
    parser.add_argument('--source', type=Path, default=ROOT / 'data/recall_bridge_pilot')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.steps < 1 or args.out.exists():
        parser.error('Positive steps and a fresh output directory are required')
    if any(args.out.resolve() == path.resolve() or path.resolve() in args.out.resolve().parents
           for path in (args.stage1, args.data, args.source)):
        parser.error('Keep outputs outside all source run/dataset directories')

    (task, dev, tokenizer, manifest, tracked, stage1_hashes, settings,
     checkpoint) = _source_inputs(args.stage1, args.data, args.source)
    recall = read_jsonl(args.data / 'recall_eval.jsonl')
    records = read_jsonl(args.data / 'recall_corpus.jsonl')
    groups = evaluation_groups(task, dev, recall)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    config = ModelConfig(**checkpoint['model_config'])
    model = RecallTransformer(config).cpu()
    model.load_state_dict(checkpoint['state_dict'])

    corpus = corpus_training_examples(records, tokenizer, config.context_length)
    qa_training_rows = list(task)
    qa_training = [answer_example(row['prompt'], row['answer'], tokenizer, config.context_length)
                   for row in qa_training_rows]
    qa_examples = {name: [answer_example(row['prompt'], row['answer'], tokenizer, config.context_length)
                          for row in rows]
                   for name, rows in groups.items()}
    sampler = RehearsalSampler(records, qa_training_rows, args.seed)

    args.out.mkdir(parents=True, exist_ok=False)
    tokenizer.save(args.out / 'tokenizer.json')
    write_jsonl(args.out / 'corpus_train.jsonl', records)
    write_jsonl(args.out / 'rehearsal_train.jsonl', qa_training_rows)
    write_jsonl(args.out / 'evaluation_inputs.jsonl',
                [dict(row, evaluation_group=name) for name, rows in groups.items() for row in rows])
    write_json(args.out / 'data_manifest.json', manifest)
    write_json(args.out / 'config.json', {
        'stage': 2,
        'training_variant': 'record_plus_qa_rehearsal',
        'stage1_directory': str(args.stage1),
        'stage1_source_sha256': stage1_hashes,
        'dataset': str(args.data),
        'dataset_sha256': tracked,
        'model': asdict(config),
        'steps': args.steps,
        'seed': args.seed,
        'batch_size': 4,
        'batch_recipe': '2 corpus + 1 context QA + 1 query-only QA',
        'lr': 0.001,
        'weight_decay': 0.01,
        'gradient_clip': 1.0,
        'device': 'cpu',
        'threads': 2,
        'torch_version': torch.__version__,
        'optimizer': 'new AdamW state; Stage 1 optimizer is not resumed',
        'training_inputs': '12 record-only rows plus Stage 1 task QA rehearsal; no recall queries or recall answers',
        'generation': settings['generation'],
        'group_counts': {name: len(rows) for name, rows in groups.items()},
        'code_sha256': {name: sha256(ROOT / 'src/modeling' / name) for name in
                        ('train_recall_stage2_rehearsal.py', 'train_recall_stage2.py',
                         'train_recall_context_triplets.py', 'train_recall_stage1.py',
                         'prepare_recall_context_triplets.py', 'prepare_recall_pilot.py',
                         'train_balanced_nationality.py', 'train_synthetic.py',
                         'training_data.py', 'transformer.py', 'input_pipeline.py')},
        'limitation': 'One small synthetic pilot/seed; rehearsal preserves QA behavior but does not by itself prove recall.',
    })
    torch.save({'model_config': asdict(config), 'state_dict': model.state_dict()}, args.out / 'initial_model.pth')

    started = time.perf_counter()
    before, raw_before = evaluate(model, tokenizer, groups, qa_examples, corpus, args.out, 'before')
    if not ready_for_stage2(before['groups']):
        raise RuntimeError('Source Stage 1 gate was not reproduced; no rehearsal training performed')
    old_predictions = read_jsonl(args.stage1 / 'predictions_after.jsonl')
    if [row for row in raw_before if row['evaluation_group'] in GROUP_COUNTS] != old_predictions:
        raise RuntimeError('Source Stage 1 generations were not reproduced before rehearsal training')
    print('PASS: all 66 saved Stage 1 outputs reproduced before rehearsal training.', flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    torch.manual_seed(args.seed)
    with (args.out / 'metrics.jsonl').open('w', encoding='utf-8') as handle:
        for step in range(1, args.steps + 1):
            entries = sampler.next_batch()
            if len(entries) != 4 or sum(kind == 'corpus' for kind, _ in entries) != 2:
                raise RuntimeError('Batch is not the required 2 corpus + 2 QA recipe')
            examples = [corpus[index] if kind == 'corpus' else qa_training[index]
                        for kind, index in entries]
            batch = collate_examples(examples)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch)['loss']
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite rehearsal training loss')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            qa_indices = [index for kind, index in entries if kind == 'qa']
            qa_modes = [qa_training_rows[index]['mode'] for index in qa_indices]
            entry = {
                'step': step,
                'batch_loss': float(loss.detach()),
                'gradient_norm': float(norm),
                'corpus_row_indices': [index for kind, index in entries if kind == 'corpus'],
                'qa_row_indices': qa_indices,
                'qa_modes': qa_modes,
                'elapsed_seconds': time.perf_counter() - started,
            }
            handle.write(json.dumps(entry) + '\n')
            handle.flush()
            if step == 1 or step % 200 == 0 or step == args.steps:
                print(json.dumps(entry), flush=True)

    after, raw_after = evaluate(model, tokenizer, groups, qa_examples, corpus, args.out, 'after')
    changes = paired_changes(raw_before, raw_after)
    paired = [{'before': before_row, 'after': after_row}
              for before_row, after_row in zip(raw_before, raw_after)]
    write_json(args.out / 'paired_changes.json', changes)
    write_jsonl(args.out / 'paired_predictions.jsonl', paired)
    sampling_totals = sampler.totals()
    if sampling_totals != {'corpus': 2 * args.steps, 'context': args.steps, 'query_only': args.steps}:
        raise RuntimeError('Sampling totals do not match the fixed rehearsal recipe')
    write_json(args.out / 'sampling_summary.json', {
        'recipe': '2 corpus + 1 context QA + 1 query-only QA',
        'total_examples': sampling_totals,
        'per_source_row': {
            'corpus': [{'row_index': i, 'player_id': records[i]['text'].splitlines()[1].split(',', 1)[0],
                        'times_sampled': sampler.exposure['corpus'][i]} for i in range(len(records))],
            'qa': [{'row_index': i, 'mode': qa_training_rows[i]['mode'],
                    'player_id': qa_training_rows[i]['player_id'],
                    'answer': qa_training_rows[i]['answer'],
                    'times_sampled': sampler.exposure['context'][i]
                    if qa_training_rows[i]['mode'] == 'context'
                    else sampler.exposure['query_only'][i]}
                   for i in range(len(qa_training_rows))],
        },
    })
    torch.save({
        'stage': 2,
        'training_variant': 'record_plus_qa_rehearsal',
        'model_config': asdict(config),
        'state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'steps': args.steps,
        'torch_rng_state': torch.get_rng_state(),
        'sampler_state': sampler.state(),
        'stage1_checkpoint_sha256': stage1_hashes['model.pth'],
    }, args.out / 'model.pth')
    saved = torch.load(args.out / 'model.pth', map_location='cpu', weights_only=True)
    restored = RecallTransformer(ModelConfig(**saved['model_config'])).eval()
    restored.load_state_dict(saved['state_dict'])
    model.eval()
    with torch.no_grad():
        check = collate_examples(corpus[:1])
        torch.testing.assert_close(model(**check)['logits'], restored(**check)['logits'], rtol=0, atol=0)
    reloaded = [dict(row, evaluation_group=name)
                for name, rows in groups.items()
                for row in generate_predictions(restored, tokenizer, rows, max_new_tokens=48)]
    if reloaded != raw_after:
        raise RuntimeError('Reloaded predictions differ')
    if (any(sha256(args.data / name) != digest for name, digest in tracked.items())
            or any(sha256(args.stage1 / name) != digest for name, digest in stage1_hashes.items())):
        raise RuntimeError('A source artifact changed during rehearsal training')

    summary = {
        'before': before,
        'after': after,
        'paired_changes': changes,
        'steps': args.steps,
        'training_variant': 'record_plus_qa_rehearsal',
        'batch_recipe': '2 corpus + 1 context QA + 1 query-only QA',
        'sampling_totals': sampling_totals,
        'checkpoint_reload_verified': True,
        'elapsed_seconds': time.perf_counter() - started,
        'limitation': 'Small synthetic pilot/seed; improved retention is not proof of recall without a successful query-only comparison.',
    }
    write_json(args.out / 'summary.json', summary)
    print('STAGE 2 QA REHEARSAL FINAL SUMMARY', flush=True)
    print(f"Corpus loss: {before['corpus_loss']:.6f} -> {after['corpus_loss']:.6f}")
    for name in groups:
        old, new = before['groups'][name], after['groups'][name]
        print(f"{name}: {old['exact_match']['correct']}/{old['exact_match']['total']} -> "
              f"{new['exact_match']['correct']}/{new['exact_match']['total']}; "
              f"after classes {json.dumps(new['by_class'])}; stops {new['stop_reasons']}; "
              f"paired changes {json.dumps(changes[name])}", flush=True)
    print(f'Sampling totals: {sampling_totals}', flush=True)
    print('PASS: checkpoint reload reproduces logits and all 90 final predictions.', flush=True)
    print(f'Rehearsal Stage 2 complete. Results: {args.out}', flush=True)


if __name__ == '__main__':
    main()
