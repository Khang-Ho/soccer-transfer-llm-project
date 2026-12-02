"""Fixed-budget record-only training, with paired recall and retention checks."""

import argparse
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import torch

from src.modeling.prepare_recall_pilot import FILES, ROOT, read_jsonl, sha256
from src.modeling.train_recall_context_triplets import GROUP_COUNTS, load_variant, ready_for_stage2
from src.modeling.train_recall_stage1 import score_group
from src.modeling.train_balanced_nationality import generate_predictions, write_json, write_jsonl
from src.modeling.train_synthetic import evaluate_loss
from src.modeling.training_data import answer_example, collate_examples, corpus_example
from src.modeling.transformer import ModelConfig, RecallTransformer


def evaluation_groups(task, dev, recall):
    groups = {'practice_context': [r for r in task if r['mode'] == 'context'],
              'practice_query_only': [r for r in task if r['mode'] == 'query_only'],
              'context_development': list(dev)}
    if {name: len(rows) for name, rows in groups.items()} != GROUP_COUNTS:
        raise ValueError('Stage 1 groups have unexpected counts')
    if len(recall) != 12 or len({r['player_id'] for r in recall}) != 12:
        raise ValueError('Expected twelve distinct recall identities')
    # Explicitly keep the record out of query-only evaluation inputs/metadata.
    queries = [{k: r[k] for k in ('player_id', 'transfer_date', 'target_field', 'mode', 'prompt', 'answer')}
               for r in recall]
    groups['recall_query_only'] = queries
    groups['recall_with_context'] = [dict(r, mode='context', prompt=original['context_prompt'])
                                      for r, original in zip(queries, recall)]
    return {name: [dict(r, example_id=f'{name}_{i:03d}') for i, r in enumerate(rows)]
            for name, rows in groups.items()}


def corpus_training_examples(records, tokenizer, context_length):
    if len(records) != 12 or any(set(r) != {'text'} for r in records):
        raise ValueError('Optimizer data must be twelve text-only CSV records')
    if any('answer=' in r['text'] or '\n\n' in r['text'] for r in records):
        raise ValueError('Queries are forbidden in record-only optimizer inputs')
    return [corpus_example(r['text'], tokenizer, context_length) for r in records]


def is_correct(row):
    return row['prediction'] == row['answer'] and row['stop_reason'] == 'eos'


def paired_changes(before, after):
    def indexed(rows):
        lookup = {(r['evaluation_group'], r['example_id']): r for r in rows}
        if len(lookup) != len(rows):
            raise ValueError('Duplicate evaluation identity')
        return lookup
    a, b = indexed(before), indexed(after)
    if set(a) != set(b):
        raise ValueError('Before and after evaluation identities differ')
    groups = {}
    for key, old in a.items():
        new = b[key]
        if any(new[k] != old[k] for k in ('prompt', 'answer', 'player_id', 'mode')):
            raise ValueError('Evaluation input changed between checkpoints')
        group = groups.setdefault(key[0], {'total': 0, 'wrong_to_correct': 0, 'correct_to_wrong': 0,
                                           'still_correct': 0, 'still_wrong': 0, 'changed_output': 0})
        group['total'] += 1
        was, now = is_correct(old), is_correct(new)
        label = ('still_correct' if now else 'correct_to_wrong') if was else ('wrong_to_correct' if now else 'still_wrong')
        group[label] += 1
        group['changed_output'] += (old['prediction'], old['stop_reason']) != (new['prediction'], new['stop_reason'])
    return groups


def evaluate(model, tokenizer, groups, qa_examples, corpus_examples, out, stage):
    scores, raw = {}, []
    print(f'EVALUATION {stage.upper()}: 66 retention checks + 12 recall queries + 12 recall contexts', flush=True)
    corpus_loss = evaluate_loss(model, corpus_examples, 4, 'cpu')
    if not math.isfinite(corpus_loss):
        raise RuntimeError('Non-finite corpus loss')
    print(f'Corpus next-character loss: {corpus_loss:.6f}', flush=True)
    for name, rows in groups.items():
        loss = evaluate_loss(model, qa_examples[name], 4, 'cpu')
        if not math.isfinite(loss):
            raise RuntimeError(f'Non-finite evaluation loss in {name}')
        predictions = generate_predictions(model, tokenizer, rows, max_new_tokens=48)
        scores[name] = {'loss': loss, **score_group(predictions, triplets=name in ('practice_context', 'context_development'))}
        if name.startswith('recall_'):
            scores[name]['constant_answer_reference'] = {'correct': 4, 'total': 12}
        raw.extend(dict(r, evaluation_group=name) for r in predictions)
        print(f'{name}: {json.dumps(scores[name])}', flush=True)
    write_json(out / f'evaluation_{stage}.json', {'corpus_loss': corpus_loss, 'groups': scores})
    write_jsonl(out / f'predictions_{stage}.jsonl', raw)
    return {'corpus_loss': corpus_loss, 'groups': scores}, raw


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
    if any(args.out.resolve() == p.resolve() or p.resolve() in args.out.resolve().parents
           for p in (args.stage1, args.data, args.source)):
        parser.error('Keep outputs outside all source run/dataset directories')
    tracked = {name: sha256(args.data / name) for name in (*FILES, 'preview.txt', 'manifest.json')}
    stage1_names = ('model.pth', 'tokenizer.json', 'config.json', 'summary.json',
                    'task_train.jsonl', 'context_dev.jsonl', 'predictions_after.jsonl')
    stage1_hashes = {name: sha256(args.stage1 / name) for name in stage1_names}
    task, dev, tokenizer, manifest = load_variant(args.data, args.source)
    settings = json.loads((args.stage1 / 'config.json').read_text(encoding='utf-8'))
    stage1_summary = json.loads((args.stage1 / 'summary.json').read_text(encoding='utf-8'))
    if (not stage1_summary['stage1_gate_passed'] or not ready_for_stage2(stage1_summary['after'])
            or settings['dataset_version'] != 'context_triplets_v2' or settings['dataset_sha256'] != tracked):
        raise ValueError('Stage 1 must have passed the gate on this exact prepared dataset')
    if settings['generation'] != {'method': 'greedy', 'max_new_tokens': 48, 'requires_eos': True}:
        raise ValueError('Unexpected Stage 1 generation protocol')
    if (read_jsonl(args.stage1 / 'task_train.jsonl') != task or read_jsonl(args.stage1 / 'context_dev.jsonl') != dev
            or sha256(args.stage1 / 'tokenizer.json') != manifest['tokenizer_sha256']):
        raise ValueError('Stage 1 snapshots/tokenizer differ from prepared data')
    recall = read_jsonl(args.data / 'recall_eval.jsonl')
    records = read_jsonl(args.data / 'recall_corpus.jsonl')
    groups = evaluation_groups(task, dev, recall)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    checkpoint = torch.load(args.stage1 / 'model.pth', map_location='cpu', weights_only=True)
    if (checkpoint['stage'] != 1 or not checkpoint['stage1_gate_passed']
            or checkpoint['steps'] != settings['steps'] or checkpoint['model_config'] != settings['model']):
        raise ValueError('Stage 1 checkpoint does not match the passed source run')
    config = ModelConfig(**checkpoint['model_config'])
    model = RecallTransformer(config).cpu()
    model.load_state_dict(checkpoint['state_dict'])
    # The only optimizer examples are made by this text-only constructor.
    corpus = corpus_training_examples(records, tokenizer, config.context_length)
    qa_examples = {name: [answer_example(r['prompt'], r['answer'], tokenizer, config.context_length) for r in rows]
                   for name, rows in groups.items()}
    args.out.mkdir(parents=True, exist_ok=False)
    tokenizer.save(args.out / 'tokenizer.json')
    write_jsonl(args.out / 'corpus_train.jsonl', records)
    write_jsonl(args.out / 'evaluation_inputs.jsonl', [dict(r, evaluation_group=name) for name, rows in groups.items() for r in rows])
    write_json(args.out / 'data_manifest.json', manifest)
    write_json(args.out / 'config.json', {
        'stage': 2, 'stage1_directory': str(args.stage1), 'stage1_source_sha256': stage1_hashes,
        'dataset': str(args.data), 'dataset_sha256': tracked, 'model': asdict(config),
        'steps': args.steps, 'seed': args.seed, 'batch_size': 4, 'lr': 0.001, 'weight_decay': 0.01,
        'gradient_clip': 1.0, 'device': 'cpu', 'threads': 2, 'torch_version': torch.__version__,
        'optimizer': 'new AdamW state; Stage 1 optimizer is not resumed',
        'training_inputs': '12 recall_corpus.jsonl text fields only; no QA rehearsal',
        'generation': settings['generation'], 'group_counts': {name: len(rows) for name, rows in groups.items()},
        'code_sha256': {name: sha256(ROOT / 'src/modeling' / name) for name in
                        ('train_recall_stage2.py', 'train_recall_context_triplets.py', 'train_recall_stage1.py',
                         'prepare_recall_context_triplets.py', 'prepare_recall_pilot.py', 'train_balanced_nationality.py',
                         'train_synthetic.py', 'training_data.py', 'transformer.py', 'input_pipeline.py')},
    })
    torch.save({'model_config': asdict(config), 'state_dict': model.state_dict()}, args.out / 'initial_model.pth')
    started = time.perf_counter()
    before, raw_before = evaluate(model, tokenizer, groups, qa_examples, corpus, args.out, 'before')
    if not ready_for_stage2(before['groups']):
        raise RuntimeError('Source Stage 1 gate was not reproduced; no corpus training performed')
    old_predictions = read_jsonl(args.stage1 / 'predictions_after.jsonl')
    if [r for r in raw_before if r['evaluation_group'] in GROUP_COUNTS] != old_predictions:
        raise RuntimeError('Source Stage 1 generations were not reproduced; no corpus training performed')
    print('PASS: all 66 saved Stage 1 outputs reproduced before corpus training.', flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    sampler = random.Random(args.seed)
    # Reset dropout RNG at the explicit Stage 2 start, independently of evaluation.
    torch.manual_seed(args.seed)
    order, cursor = [], 0
    with (args.out / 'metrics.jsonl').open('w', encoding='utf-8') as handle:
        for step in range(1, args.steps + 1):
            if cursor >= len(order):
                order = list(range(len(corpus)))
                sampler.shuffle(order)
                cursor = 0
            indices = order[cursor:cursor + 4]
            cursor += len(indices)
            batch = collate_examples([corpus[i] for i in indices])
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch)['loss']
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite corpus training loss')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            entry = {'step': step, 'corpus_batch_loss': float(loss.detach()), 'gradient_norm': float(norm),
                     'corpus_row_indices': indices, 'elapsed_seconds': time.perf_counter() - started}
            handle.write(json.dumps(entry) + '\n')
            handle.flush()
            if step == 1 or step % 200 == 0 or step == args.steps:
                print(json.dumps(entry), flush=True)
    after, raw_after = evaluate(model, tokenizer, groups, qa_examples, corpus, args.out, 'after')
    changes = paired_changes(raw_before, raw_after)
    paired = [{'before': a, 'after': b} for a, b in zip(raw_before, raw_after)]
    write_json(args.out / 'paired_changes.json', changes)
    write_jsonl(args.out / 'paired_predictions.jsonl', paired)
    torch.save({'stage': 2, 'model_config': asdict(config), 'state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(), 'steps': args.steps,
                'torch_rng_state': torch.get_rng_state(), 'sampler_rng_state': sampler.getstate(),
                'sampler_order': order, 'sampler_cursor': cursor,
                'stage1_checkpoint_sha256': stage1_hashes['model.pth']}, args.out / 'model.pth')
    saved = torch.load(args.out / 'model.pth', map_location='cpu', weights_only=True)
    restored = RecallTransformer(ModelConfig(**saved['model_config'])).eval()
    restored.load_state_dict(saved['state_dict'])
    model.eval()
    with torch.no_grad():
        check = collate_examples(corpus[:1])
        torch.testing.assert_close(model(**check)['logits'], restored(**check)['logits'], rtol=0, atol=0)
    reloaded = [dict(r, evaluation_group=name) for name, rows in groups.items()
                for r in generate_predictions(restored, tokenizer, rows, max_new_tokens=48)]
    if reloaded != raw_after:
        raise RuntimeError('Reloaded predictions differ')
    if (any(sha256(args.data / name) != digest for name, digest in tracked.items())
            or any(sha256(args.stage1 / name) != digest for name, digest in stage1_hashes.items())):
        raise RuntimeError('A source artifact changed during Stage 2')
    summary = {'before': before, 'after': after, 'paired_changes': changes, 'steps': args.steps,
               'checkpoint_reload_verified': True, 'elapsed_seconds': time.perf_counter() - started,
               'limitation': 'One small synthetic pilot/seed, no shuffled-label control. Low query scores may reflect task forgetting; corpus loss is not query recall accuracy.'}
    write_json(args.out / 'summary.json', summary)
    print('STAGE 2 FINAL SUMMARY', flush=True)
    print(f"Corpus loss: {before['corpus_loss']:.6f} -> {after['corpus_loss']:.6f}")
    for name in groups:
        old, new = before['groups'][name], after['groups'][name]
        print(f"{name}: {old['exact_match']['correct']}/{old['exact_match']['total']} -> "
              f"{new['exact_match']['correct']}/{new['exact_match']['total']}; "
              f"after classes {json.dumps(new['by_class'])}; stops {new['stop_reasons']}; "
              f"paired changes {json.dumps(changes[name])}", flush=True)
    print('PASS: checkpoint reload reproduces logits and all 90 final predictions.', flush=True)
    print(f'Fixed-budget Stage 2 complete. No claim of recall success from PASS alone. Results: {args.out}', flush=True)


if __name__ == '__main__':
    main()
