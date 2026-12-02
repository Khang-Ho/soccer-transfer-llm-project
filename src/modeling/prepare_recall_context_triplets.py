"""Prepare a separate Stage 1 variant; preserve recall and development files."""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from src.modeling.input_pipeline import CharacterTokenizer
from src.modeling.prepare_balanced_nationality import VALUES
from src.modeling.prepare_recall_pilot import FILES, ROOT, build, example, read_jsonl, sha256, verify

PRESERVED = ('context_dev.jsonl', 'recall_corpus.jsonl', 'recall_eval.jsonl')


def build_variant(original, seed=42):
    queries = [dict(row) for row in original['task_train.jsonl'] if row['mode'] == 'query_only']
    rows = queries + [example(row['player_id'], label, True) for row in queries for label in VALUES]
    random.Random(seed).shuffle(rows)
    return {**original, 'task_train.jsonl': rows}


def validate_variant(original, variant, tokenizer):
    for name in PRESERVED:
        if variant[name] != original[name]:
            raise ValueError(f'Original development/recall rows changed: {name}')
    queries = [r for r in original['task_train.jsonl'] if r['mode'] == 'query_only']
    new_queries = [r for r in variant['task_train.jsonl'] if r['mode'] == 'query_only']
    def canonical_rows(rows):
        return Counter(json.dumps(r, sort_keys=True) for r in rows)
    if canonical_rows(queries) != canonical_rows(new_queries):
        raise ValueError('Query-only practice facts must remain unchanged')
    grouped = defaultdict(list)
    for row in variant['task_train.jsonl']:
        if row['mode'] not in ('context', 'query_only') or row['answer'] not in VALUES:
            raise ValueError('Unexpected practice mode or label')
        if row != example(row['player_id'], row['answer'], row['mode'] == 'context'):
            raise ValueError('Noncanonical practice example')
        ids = tokenizer.encode(row['prompt'], bos=True, strict=True)
        target = tokenizer.encode(row['answer'], eos=True, strict=True)
        if len(ids) + len(target) > 2048 or tokenizer.decode(ids) != row['prompt']:
            raise ValueError('Tokenization or context limit check failed')
        grouped[row['player_id']].append(row)
    if set(grouped) != {r['player_id'] for r in queries} or len(grouped) != 12:
        raise ValueError('Practice identities must match the 12 original identities')
    for group in grouped.values():
        contexts = [r for r in group if r['mode'] == 'context']
        if len(group) != 4 or Counter(r['answer'] for r in contexts) != Counter(VALUES):
            raise ValueError('Each ID needs three context variants and one fixed query-only example')
        if len({r['prompt'].replace(r['answer'], '<COUNTRY>') for r in contexts}) != 1:
            raise ValueError('Context variants must differ only in the nationality cell')
    counts = {mode: dict(sorted(Counter(r['answer'] for r in variant['task_train.jsonl']
                                      if r['mode'] == mode).items())) for mode in ('context', 'query_only')}
    if counts != {'context': dict.fromkeys(VALUES, 12), 'query_only': dict.fromkeys(VALUES, 4)}:
        raise ValueError('Practice labels are unbalanced')
    return {'practice_ids': 12, 'practice_examples': 48, 'context_examples': 36, 'query_only_examples': 12,
            'counts_by_mode': counts, 'context_triplets_checked': 12,
            'development_unchanged': True, 'recall_corpus_unchanged': True, 'recall_evaluation_unchanged': True,
            'training_sampler_note': 'Runner not changed. Proposed future batches: 2 context + 2 query-only, not uniform sampling over these 48 rows.'}


def load_original(directory, tokenizer_path):
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    if sha256(tokenizer_path) != manifest['tokenizer_sha256']:
        raise ValueError('Original tokenizer changed')
    for name in (*FILES, 'preview.txt'):
        if sha256(directory / name) != manifest['output_sha256'][name]:
            raise ValueError(f'Original source file changed: {name}')
    excluded = set()
    for name, expected in manifest['source_sha256'].items():
        path = ROOT / name
        if sha256(path) != expected:
            raise ValueError(f'Original exclusion source changed: {name}')
        key = 'player_id' if name.startswith('data/balanced_nationality/') else 'Player ID'
        with path.open(encoding='utf-8') as handle:
            excluded.update(json.loads(line)[key] for line in handle)
    original = {name: read_jsonl(directory / name) for name in FILES}
    tokenizer = CharacterTokenizer.load(tokenizer_path)
    if verify(original, tokenizer, excluded) != manifest['summary'] or original != build(excluded, manifest['seed']):
        raise ValueError('Original pilot data no longer reproduce their preparation')
    return original, tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'data/recall_bridge_pilot')
    parser.add_argument('--out', type=Path, default=ROOT / 'data/recall_bridge_context_triplets')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if args.out.resolve() == args.source.resolve() or args.source.resolve() in args.out.resolve().parents:
        parser.error('Keep the new dataset separate from the original pilot')
    if not args.check_only and args.out.exists():
        parser.error('Output exists. Use --check-only or a new --out directory; do not overwrite.')
    tokenizer_path = ROOT / 'data/pilot/tokenizer.json'
    source_hashes = {name: sha256(args.source / name) for name in (*FILES, 'manifest.json', 'preview.txt')}
    original, tokenizer = load_original(args.source, tokenizer_path)
    if args.check_only:
        manifest = json.loads((args.out / 'manifest.json').read_text(encoding='utf-8'))
        if manifest['source_sha256'] != source_hashes or manifest['tokenizer_sha256'] != sha256(tokenizer_path):
            raise ValueError('Source pilot or tokenizer changed since preparation')
        for name in (*FILES, 'preview.txt'):
            if sha256(args.out / name) != manifest['output_sha256'][name]:
                raise ValueError(f'New dataset file changed: {name}')
        variant = {name: read_jsonl(args.out / name) for name in FILES}
        if variant != build_variant(original, manifest['seed']):
            raise ValueError('Variant does not reproduce the recorded seed')
    else:
        variant = build_variant(original, args.seed)
    summary = validate_variant(original, variant, tokenizer)
    for name in PRESERVED:
        if args.check_only and sha256(args.out / name) != source_hashes[name]:
            raise ValueError(f'Preserved file is not byte-identical: {name}')
    if args.check_only:
        if manifest['summary'] != summary:
            raise ValueError('New summary differs from the saved summary')
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        for name in PRESERVED:
            (args.out / name).write_bytes((args.source / name).read_bytes())
        (args.out / 'task_train.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in variant['task_train.jsonl']), encoding='utf-8')
        group_id = min(r['player_id'] for r in variant['task_train.jsonl'])
        group = [r for r in variant['task_train.jsonl'] if r['player_id'] == group_id]
        preview = ['CONTEXT PRACTICE: hypothetical alternatives; the supplied cell determines the answer.\n']
        for row in sorted((r for r in group if r['mode'] == 'context'), key=lambda r: r['answer']):
            preview.append(f"\n--- {row['answer']} ---\n{row['prompt']}\nTraining target (separate): {row['answer']}\n")
        row = next(r for r in group if r['mode'] == 'query_only')
        preview.append(f"\nQUERY-ONLY PRACTICE: original fixed fact for the same ID\n{row['prompt']}\nTraining target (separate): {row['answer']}\n")
        (args.out / 'preview.txt').write_text(''.join(preview), encoding='utf-8')
        manifest = {'dataset_version': 'context_triplets_v2', 'source_directory': str(args.source), 'seed': args.seed,
                    'source_sha256': source_hashes, 'tokenizer_sha256': sha256(tokenizer_path), 'summary': summary,
                    'output_sha256': {name: sha256(args.out / name) for name in (*FILES, 'preview.txt')},
                    'limitation': 'Revised practice task, not a controlled single-factor training comparison. Existing Stage 1 runner does not yet support this dataset.'}
        (args.out / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    if any(sha256(args.source / name) != digest for name, digest in source_hashes.items()):
        raise RuntimeError('Original pilot changed during preparation/checking')
    print('STAGE 1 CONTEXT-TRIPLET DATA SUMMARY')
    print(json.dumps(summary, indent=2))
    print('PASS: original practice IDs and fixed query facts preserved; A/B/C context triplets balanced; dev/recall unchanged.')
    print(f'Files: {args.out}\nInspect preview.txt. Runner unchanged; no training performed.')


if __name__ == '__main__':
    main()
