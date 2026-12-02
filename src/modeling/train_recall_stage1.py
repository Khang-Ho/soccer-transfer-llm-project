"""Train query practice only, then stop at a three-group readiness check."""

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
from src.modeling.prepare_recall_pilot import FILES, ROOT, build, read_jsonl, sha256, verify
from src.modeling.train_balanced_nationality import generate_predictions, write_json, write_jsonl
from src.modeling.train_synthetic import evaluate_loss
from src.modeling.training_data import answer_example, collate_examples
from src.modeling.transformer import ModelConfig, RecallTransformer

GROUP_COUNTS = {'practice_context': 12, 'practice_query_only': 12, 'context_development': 18}


def practice_groups(task_rows, dev_rows):
    """Return only Stage 1 groups, never corpus or recall-evaluation examples."""
    groups = {
        'practice_context': [r for r in task_rows if r['mode'] == 'context'],
        'practice_query_only': [r for r in task_rows if r['mode'] == 'query_only'],
        'context_development': list(dev_rows),
    }
    if len(task_rows) != 24 or any(len(rows) != GROUP_COUNTS[name] for name, rows in groups.items()):
        raise ValueError('Expected 12 context + 12 query-only practice, and 18 development examples')
    for name, rows in groups.items():
        groups[name] = [{**r, 'example_id': f'{name}_{i:03d}'} for i, r in enumerate(rows)]
    return groups


def score_group(predictions, triplets=False):
    if not predictions:
        raise ValueError('Cannot score an empty group')

    def correct(r):
        return r['prediction'] == r['answer'] and r['stop_reason'] == 'eos'

    counts = Counter(r['answer'] for r in predictions)
    if set(counts) != {'Testland A', 'Testland B', 'Testland C'}:
        raise ValueError('Expected all A/B/C target classes')
    total = len(predictions)
    score = {
        'exact_match': {'correct': sum(correct(r) for r in predictions), 'total': total},
        'by_class': {label: {'correct': sum(correct(r) for r in predictions if r['answer'] == label), 'total': n}
                     for label, n in sorted(counts.items())},
        'stop_reasons': dict(Counter(r['stop_reason'] for r in predictions)),
    }
    if triplets:
        grouped = defaultdict(list)
        for r in predictions:
            grouped[r['player_id']].append(r)
        if any(Counter(r['answer'] for r in group) != Counter({'Testland A': 1, 'Testland B': 1, 'Testland C': 1})
               for group in grouped.values()):
            raise ValueError('Development group must contain full A/B/C triplets')
        score['complete_triplets'] = {'correct': sum(all(correct(r) for r in group) for group in grouped.values()),
                                      'total': len(grouped)}
    return score


def ready_for_stage2(evaluation):
    return all(evaluation[name]['exact_match']['total'] == count
               and evaluation[name]['exact_match']['correct'] == count
               for name, count in GROUP_COUNTS.items())


def load_pilot(directory, tokenizer_path):
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    if sha256(tokenizer_path) != manifest['tokenizer_sha256']:
        raise ValueError('Tokenizer changed after pilot data preparation')
    for name in (*FILES, 'preview.txt'):
        if sha256(directory / name) != manifest['output_sha256'][name]:
            raise ValueError(f'Pilot file changed: {name}')
    excluded = set()
    for name, expected in manifest['source_sha256'].items():
        source = ROOT / name
        if sha256(source) != expected:
            raise ValueError(f'ID exclusion source changed: {name}')
        key = 'player_id' if name.startswith('data/balanced_nationality/') else 'Player ID'
        with source.open(encoding='utf-8') as handle:
            excluded.update(json.loads(line)[key] for line in handle)
    tokenizer = CharacterTokenizer.load(tokenizer_path)
    datasets = {name: read_jsonl(directory / name) for name in FILES}
    if verify(datasets, tokenizer, excluded) != manifest['summary'] or datasets != build(excluded, manifest['seed']):
        raise ValueError('Pilot data do not reproduce their recorded preparation')
    # Recall labels are inspected for data integrity only, never returned for training.
    return datasets['task_train.jsonl'], datasets['context_dev.jsonl'], tokenizer, manifest


def evaluate(model, tokenizer, groups, examples, out, stage):
    results, raw = {}, []
    print(f'EVALUATION {stage.upper()}: practice 12 + 12, development 18', flush=True)
    for name, rows in groups.items():
        loss = evaluate_loss(model, examples[name], 4, 'cpu')
        if not math.isfinite(loss):
            raise RuntimeError(f'Non-finite loss in {name}')
        predictions = generate_predictions(model, tokenizer, rows, max_new_tokens=48)
        results[name] = {'loss': loss, **score_group(predictions, triplets=name == 'context_development')}
        raw.extend({**r, 'evaluation_group': name} for r in predictions)
        print(f'{name}: {json.dumps(results[name])}', flush=True)
    write_json(out / f'evaluation_{stage}.json', results)
    write_jsonl(out / f'predictions_{stage}.jsonl', raw)
    return results, raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/recall_bridge_pilot')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=3000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.steps < 1 or args.out.exists():
        parser.error('Positive steps and a fresh output directory are required')
    if args.out.resolve() == args.data.resolve() or args.data.resolve() in args.out.resolve().parents:
        parser.error('Keep run outputs outside the prepared dataset directory')

    tokenizer_path = ROOT / 'data/pilot/tokenizer.json'
    tracked = {name: sha256(args.data / name) for name in (*FILES, 'preview.txt', 'manifest.json')}
    task, dev, tokenizer, data_manifest = load_pilot(args.data, tokenizer_path)
    groups = practice_groups(task, dev)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    sampler = random.Random(args.seed)
    config = ModelConfig(vocab_size=tokenizer.vocab_size, d_model=32, n_heads=4, n_layers=2,
                         feedforward_dim=128, dropout=0.1, context_length=2048)
    model = RecallTransformer(config).cpu()
    # The only examples optimized during Stage 1 are the 24 task_train rows.
    training = [answer_example(r['prompt'], r['answer'], tokenizer, config.context_length) for r in task]
    evaluation_examples = {name: [answer_example(r['prompt'], r['answer'], tokenizer, config.context_length)
                                  for r in rows] for name, rows in groups.items()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    args.out.mkdir(parents=True, exist_ok=False)
    tokenizer.save(args.out / 'tokenizer.json')
    write_json(args.out / 'data_manifest.json', data_manifest)
    write_jsonl(args.out / 'task_train.jsonl', task)
    write_jsonl(args.out / 'context_dev.jsonl', dev)
    write_json(args.out / 'config.json', {
        'stage': 'query practice only; no corpus training or recall evaluation',
        'steps': args.steps, 'seed': args.seed, 'model': asdict(config), 'parameters': model.parameter_count,
        'batch_size': 4, 'lr': 0.001, 'weight_decay': 0.01, 'gradient_clip': 1.,
        'device': 'cpu', 'threads': 2, 'torch_version': torch.__version__, 'deterministic_algorithms': True,
        'generation': {'method': 'greedy', 'max_new_tokens': 48, 'requires_eos': True},
        'dataset': str(args.data), 'dataset_sha256': tracked, 'optimizer_input_file': 'task_train.jsonl',
        'code_sha256': {name: sha256(ROOT / 'src/modeling' / name) for name in
                        ('train_recall_stage1.py', 'prepare_recall_pilot.py', 'transformer.py', 'training_data.py',
                         'train_balanced_nationality.py', 'train_synthetic.py', 'input_pipeline.py')},
        'readiness_rule': 'All three groups must score 12/12, 12/12 and 18/18; Stage 2 is never run automatically.',
    })
    torch.save({'model_config': asdict(config), 'state_dict': model.state_dict()}, args.out / 'initial_model.pth')
    started = time.perf_counter()
    print(f'Stage 1 only: 24 practice examples; 18 development checks; parameters {model.parameter_count}', flush=True)
    before, _ = evaluate(model, tokenizer, groups, evaluation_examples, args.out, 'before')
    order, cursor = [], 0
    with (args.out / 'metrics.jsonl').open('w', encoding='utf-8') as handle:
        for step in range(1, args.steps + 1):
            if cursor >= len(order):
                order = list(range(len(training)))
                sampler.shuffle(order)
                cursor = 0
            batch = collate_examples([training[i] for i in order[cursor:cursor + 4]])
            cursor += batch['input_ids'].shape[0]
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch)['loss']
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            entry = {'step': step, 'batch_loss': float(loss.detach()), 'gradient_norm': float(norm),
                     'elapsed_seconds': time.perf_counter() - started}
            handle.write(json.dumps(entry) + '\n')
            handle.flush()
            if step == 1 or step % 500 == 0 or step == args.steps:
                print(json.dumps(entry), flush=True)
    after, predictions = evaluate(model, tokenizer, groups, evaluation_examples, args.out, 'after')
    passed = ready_for_stage2(after)
    torch.save({'stage': 1, 'model_config': asdict(config), 'state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(), 'steps': args.steps,
                'torch_rng_state': torch.get_rng_state(), 'sampler_rng_state': sampler.getstate(),
                'sampler_order': order, 'sampler_cursor': cursor, 'stage1_gate_passed': passed}, args.out / 'model.pth')
    saved = torch.load(args.out / 'model.pth', map_location='cpu', weights_only=True)
    restored = RecallTransformer(ModelConfig(**saved['model_config'])).eval()
    restored.load_state_dict(saved['state_dict'])
    model.eval()
    check = collate_examples(training[:1])
    with torch.no_grad():
        torch.testing.assert_close(model(**check)['logits'], restored(**check)['logits'], rtol=0, atol=0)
    reloaded = [dict(r, evaluation_group=name) for name, rows in groups.items()
                for r in generate_predictions(restored, tokenizer, rows, max_new_tokens=48)]
    if reloaded != predictions:
        raise RuntimeError('Reloaded model predictions differ')
    if any(sha256(args.data / name) != digest for name, digest in tracked.items()):
        raise RuntimeError('Prepared data changed during training')
    summary = {'before': before, 'after': after, 'stage1_gate_passed': passed,
               'checkpoint_reload_verified': True, 'steps': args.steps,
               'elapsed_seconds': time.perf_counter() - started,
               'limitation': 'Stage 1 checks task learning only. No recall facts have been trained or scored; no Stage 2 executed.'}
    write_json(args.out / 'summary.json', summary)
    print('STAGE 1 FINAL SUMMARY', flush=True)
    for name, result in after.items():
        score = result['exact_match']
        print(f"{name}: {score['correct']}/{score['total']}; loss {result['loss']:.6f}; "
              f"classes {json.dumps(result['by_class'])}; stops {result['stop_reasons']}", flush=True)
    print(f'Stage 1 gate: {"PASS" if passed else "NOT PASSED — review before proceeding"}', flush=True)
    print('PASS: checkpoint reload reproduces logits and all 42 final predictions.', flush=True)
    print(f'Stopped after Stage 1. Results saved to {args.out}; no Stage 2 or recall scoring run.', flush=True)


if __name__ == '__main__':
    main()
