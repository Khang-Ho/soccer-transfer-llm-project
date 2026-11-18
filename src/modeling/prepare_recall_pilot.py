"""Prepare disjoint query-practice and corpus-only recall data; no model is loaded."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from src.modeling.input_pipeline import CharacterTokenizer, canonical_query
from src.modeling.prepare_balanced_nationality import ROOT, VALUES, make_prompt, read_jsonl, sha256

FIELD = 'Country of Citizenship'
TRANSFER_DATE = '2022-01-01'
FILES = ('task_train.jsonl', 'context_dev.jsonl', 'recall_corpus.jsonl', 'recall_eval.jsonl')


def example(player_id, answer, with_context):
    item = {'player_id': player_id, 'transfer_date': TRANSFER_DATE, 'target_field': FIELD}
    return {**item, 'mode': 'context' if with_context else 'query_only',
            'prompt': make_prompt(player_id, TRANSFER_DATE, answer) if with_context else canonical_query(item),
            'answer': answer}


def build(excluded, seed):
    rng = random.Random(seed)
    ids = iter(rng.sample([i for i in range(920000000, 920001000) if i not in excluded], 30))

    def balanced_players(size):
        labels = list(VALUES) * (size // len(VALUES))
        rng.shuffle(labels)
        return [(next(ids), label) for label in labels]

    task = [example(player_id, label, with_context)
            for player_id, label in balanced_players(12) for with_context in (True, False)]
    dev = [example(player_id, label, True) for player_id in (next(ids) for _ in range(6)) for label in VALUES]
    recall = []
    corpus = []
    for player_id, label in balanced_players(12):
        row = example(player_id, label, False)
        context = example(player_id, label, True)['prompt']
        recall.append({**row, 'context_prompt': context})
        corpus.append({'text': context.split('\n\n', 1)[0]})
    datasets = dict(zip(FILES, (task, dev, corpus, recall)))
    for rows in datasets.values():
        rng.shuffle(rows)
    return datasets


def verify(datasets, tokenizer, excluded):
    task, dev, corpus, recall = (datasets[name] for name in FILES)
    split_ids = [{row['player_id'] for row in rows} for rows in (task, dev, recall)]
    if ([len(s) for s in split_ids] != [12, 6, 12] or len(set.union(*split_ids)) != 30
            or set.union(*split_ids) & excluded):
        raise ValueError('Expected 30 new IDs, disjoint across task, development and recall groups')

    for rows, group, modes in ((task, 'task', ('context', 'query_only')),
                               (dev, 'dev', ('context',)), (recall, 'recall', ('query_only',))):
        per_id = {i: [] for i in {r['player_id'] for r in rows}}
        for row in rows:
            mode, label = row['mode'], row['answer']
            if mode not in modes or label not in VALUES:
                raise ValueError('Unexpected mode or answer')
            canonical = example(row['player_id'], label, mode == 'context')
            if group == 'recall':
                canonical['context_prompt'] = example(row['player_id'], label, True)['prompt']
            if row != canonical:
                raise ValueError('Noncanonical record, prompt or answer')
            per_id[row['player_id']].append((mode, label))
            for prompt in (row['prompt'], row.get('context_prompt', row['prompt'])):
                size = len(tokenizer.encode(prompt, bos=True, strict=True))
                size += len(tokenizer.encode(label, eos=True, strict=True))
                if size > 2048:
                    raise ValueError('Example exceeds the model context limit')
        for items in per_id.values():
            if group == 'dev':
                expected = [('context', label) for label in VALUES]
            else:
                expected = [(mode, items[0][1]) for mode in modes]
            if Counter(items) != Counter(expected):
                raise ValueError('Missing, duplicated or inconsistent variants for an ID')
        for mode in modes:
            counts = Counter(row['answer'] for row in rows if row['mode'] == mode)
            if counts != Counter({label: 6 if group == 'dev' else 4 for label in VALUES}):
                raise ValueError(f'Unbalanced answers for {group} / {mode}')

    expected_corpus = Counter(r['context_prompt'].split('\n\n', 1)[0] for r in recall)
    if (any(set(row) != {'text'} for row in corpus)
            or Counter(row['text'] for row in corpus) != expected_corpus):
        raise ValueError('Stage 2 must contain precisely the recall IDs as record-only CSV text')
    for row in corpus:
        text = row['text']
        if '\n\n' in text or 'answer=' in text or len(tokenizer.encode(text, bos=True, eos=True, strict=True)) > 2048:
            raise ValueError('Stage 2 text must be a standalone table within the context limit')

    return {
        'task_training': {'ids': 12, 'context_qa': 12, 'query_only_qa': 12, 'per_label_per_mode': 4},
        'context_development': {'ids': 6, 'context_qa': 18, 'per_label': 6},
        'corpus_training': {'ids': 12, 'record_only': 12, 'query_answer_pairs': 0},
        'recall_evaluation': {'ids': 12, 'query_only': 12, 'per_label': 4,
                              'constant_answer_reference': {'correct': 4, 'total': 12}},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'data/recall_bridge_pilot')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if not args.check_only and args.out.exists():
        parser.error('Output exists; use --check-only or choose a fresh --out directory')

    tokenizer_path = ROOT / 'data/pilot/tokenizer.json'
    sources = ['data/structures/key_value.jsonl', 'data/synthetic/train_records.jsonl',
               'data/synthetic/validation_records.jsonl', 'data/balanced_nationality/train.jsonl',
               'data/balanced_nationality/validation.jsonl']
    excluded = set()
    for name in sources:
        key = 'player_id' if name.startswith('data/balanced_nationality/') else 'Player ID'
        with (ROOT / name).open(encoding='utf-8') as handle:
            excluded.update(json.loads(line)[key] for line in handle)
    source_hashes = {name: sha256(ROOT / name) for name in sources}
    tokenizer = CharacterTokenizer.load(tokenizer_path)
    tokenizer_hash = sha256(tokenizer_path)
    if args.check_only:
        manifest = json.loads((args.out / 'manifest.json').read_text(encoding='utf-8'))
        if manifest['source_sha256'] != source_hashes or manifest['tokenizer_sha256'] != tokenizer_hash:
            raise ValueError('Token vocabulary or ID exclusion sources changed')
        for name in (*FILES, 'preview.txt'):
            if sha256(args.out / name) != manifest['output_sha256'][name]:
                raise ValueError(f'Saved file changed: {name}')
        datasets = {name: read_jsonl(args.out / name) for name in FILES}
        summary = verify(datasets, tokenizer, excluded)
        if datasets != build(excluded, manifest['seed']) or summary != manifest['summary']:
            raise ValueError('Saved data do not reproduce the recorded seed and setup')
    else:
        datasets = build(excluded, args.seed)
        summary = verify(datasets, tokenizer, excluded)
        args.out.mkdir(parents=True, exist_ok=False)
        for name, rows in datasets.items():
            (args.out / name).write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
        practice = next(r for r in datasets[FILES[0]] if r['mode'] == 'query_only')
        held = datasets[FILES[3]][0]
        table = held['context_prompt'].split('\n\n', 1)[0]
        preview = (f"STAGE 1: query practice (separate ID)\n{practice['prompt']}\n"
                   f"Training target: {practice['answer']}\n\n"
                   f"STAGE 2: the only training text for this recall ID\n{table}\n\n"
                   f"RECALL EVALUATION: same Stage 2 ID, query only\n{held['prompt']}\n"
                   f"Expected answer (scoring only): {held['answer']}\n")
        (args.out / 'preview.txt').write_text(preview, encoding='utf-8')
        manifest = {'seed': args.seed, 'summary': summary, 'tokenizer_sha256': tokenizer_hash,
                    'source_sha256': source_hashes,
                    'output_sha256': {name: sha256(args.out / name) for name in (*FILES, 'preview.txt')}}
        (args.out / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')

    print('RECALL PILOT DATA SUMMARY')
    for name, counts in summary.items():
        print(f'{name}: {json.dumps(counts)}')
    print('PASS: disjoint IDs, balanced A/B/C, verified tokenizer, and record-only Stage 2 inputs.')
    print(f'Files: {args.out}\nInspect preview.txt. No model was loaded or trained.')


if __name__ == '__main__':
    main()
