"""Prepare/check the balanced one-field task; no model is trained here."""

import argparse
import csv
import hashlib
import io
import json
import random
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

from src.modeling.input_pipeline import CharacterTokenizer, canonical_query

ROOT = Path(__file__).resolve().parents[2]
VALUES = ('Testland A', 'Testland B', 'Testland C')


def read_jsonl(path):
    with path.open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_prompt(player_id, transfer_date, nationality):
    buffer = io.StringIO(newline='')
    writer = csv.writer(buffer, lineterminator='\n')
    writer.writerow(['Player ID', 'Transfer Date', 'Country of Citizenship'])
    writer.writerow([player_id, transfer_date, nationality])
    query = canonical_query({'player_id':player_id, 'transfer_date':transfer_date,
                             'target_field':'Country of Citizenship'})
    return buffer.getvalue() + '\n' + query


def build_dataset(excluded_ids, seed=42):
    rng = random.Random(seed)
    identities = []
    candidate = 910000000
    while len(identities) < 18:
        if candidate not in excluded_ids:
            identities.append((candidate, (date(2020,1,1)+timedelta(days=len(identities))).isoformat()))
        candidate += 1
    rng.shuffle(identities)
    splits = {}
    for split, bases in [('train',identities[:12]), ('validation',identities[12:])]:
        rows = []
        for player_id, transfer_date in bases:
            for value in VALUES:
                rows.append({'example_id':f'{split}_{player_id}_{value[-1]}',
                             'group_id':f'player_{player_id}', 'split':split,
                             'player_id':player_id, 'transfer_date':transfer_date,
                             'target_field':'Country of Citizenship',
                             'mode':'context', 'structure':'tabular',
                             'prompt':make_prompt(player_id,transfer_date,value), 'answer':value})
        rng.shuffle(rows)
        splits[split] = rows
    return splits


def validate_dataset(splits, tokenizer, excluded_ids):
    summary, split_ids, example_ids = {}, {}, set()
    for split, expected_groups in [('train',12),('validation',6)]:
        rows = splits[split]
        groups = defaultdict(list)
        lengths = []
        for row in rows:
            if row['example_id'] in example_ids:
                raise ValueError('Duplicate example ID')
            example_ids.add(row['example_id'])
            if row['player_id'] in excluded_ids:
                raise ValueError('ID overlaps existing real/synthetic data')
            if row['split'] != split or row['mode'] != 'context' or row['structure'] != 'tabular':
                raise ValueError('Incorrect split, mode or representation')
            if row['target_field'] != 'Country of Citizenship' or row['answer'] not in VALUES:
                raise ValueError('Invalid target field or answer')
            if row['group_id'] != f"player_{row['player_id']}":
                raise ValueError('Invalid triplet identity')
            if row['prompt'] != make_prompt(row['player_id'],row['transfer_date'],row['answer']):
                raise ValueError('Prompt is not the canonical one-cell variant')
            tokens = tokenizer.encode(row['prompt'],bos=True,strict=True)
            answer_tokens = tokenizer.encode(row['answer'],eos=True,strict=True)
            if len(tokens) + len(answer_tokens) > 2048:
                raise ValueError('Training sequence exceeds context limit')
            if tokenizer.decode(tokens) != row['prompt']:
                raise ValueError('Tokenizer round-trip failed')
            lengths.append(len(tokens))
            groups[row['group_id']].append(row)
        if len(groups) != expected_groups or len(rows) != expected_groups * 3:
            raise ValueError('Unexpected example/group counts')
        for group in groups.values():
            if Counter(r['answer'] for r in group) != Counter(VALUES):
                raise ValueError('Each identity must have exactly one A/B/C variant')
            if len({(r['player_id'],r['transfer_date']) for r in group}) != 1:
                raise ValueError('Triplet identity or date changed')
            normalized = {r['prompt'].replace(r['answer'],'<COUNTRY>') for r in group}
            if len(normalized) != 1:
                raise ValueError('Triplet differs outside the nationality cell')
            if len({len(tokenizer.encode(r['prompt'],bos=True,strict=True)) for r in group}) != 1:
                raise ValueError('Triplet token positions changed')
        split_ids[split] = {r['player_id'] for r in rows}
        summary[split] = {'base_identities':len(groups),'examples':len(rows),
                          'answer_counts':dict(sorted(Counter(r['answer'] for r in rows).items())),
                          'input_tokens_min':min(lengths),'input_tokens_max':max(lengths),
                          'always_C_reference':{'correct':expected_groups,'total':len(rows)},
                          'triplets_checked':len(groups)}
    if split_ids['train'] & split_ids['validation']:
        raise ValueError('Train and validation IDs overlap')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'data/balanced_nationality')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--check-only',action='store_true',help='Validate existing files without rewriting them')
    args = parser.parse_args()
    sources = [ROOT/'data/structures/key_value.jsonl', ROOT/'data/synthetic/train_records.jsonl',
               ROOT/'data/synthetic/validation_records.jsonl']
    excluded = set()
    source_hashes = {}
    for path in sources:
        # Only IDs are used; existing real QA answers never enter this task.
        with path.open(encoding='utf-8') as handle:
            for line in handle:
                excluded.add(json.loads(line)['Player ID'])
        source_hashes[str(path.relative_to(ROOT))] = sha256(path)
    tokenizer_path = ROOT/'data/pilot/tokenizer.json'
    tokenizer = CharacterTokenizer.load(tokenizer_path)
    if args.check_only:
        manifest = json.loads((args.out/'manifest.json').read_text(encoding='utf-8'))
        if manifest['tokenizer_sha256'] != sha256(tokenizer_path) or manifest['source_hashes'] != source_hashes:
            raise ValueError('Tokenizer or exclusion sources changed since preparation')
        splits = {s:read_jsonl(args.out/f'{s}.jsonl') for s in ('train','validation')}
        for name,digest in manifest['output_hashes'].items():
            if sha256(args.out/name) != digest:
                raise ValueError(f'Saved file changed: {name}')
        summary = validate_dataset(splits,tokenizer,excluded)
        if summary != manifest['summary']:
            raise ValueError('Summary differs from saved manifest')
    else:
        if args.out.exists():
            parser.error('Output already exists. Use --check-only or a new --out directory; do not overwrite.')
        splits = build_dataset(excluded,args.seed)
        summary = validate_dataset(splits,tokenizer,excluded)
        args.out.mkdir(parents=True,exist_ok=False)
        for split,rows in splits.items():
            (args.out/f'{split}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
        preview = ['One matched validation triplet. These are hypothetical alternatives, not three independent players.\n']
        first_group = splits['validation'][0]['group_id']
        for row in sorted([r for r in splits['validation'] if r['group_id']==first_group], key=lambda r:r['answer']):
            preview.append(f"\n--- {row['answer']} ---\n{row['prompt']}\n\nExpected answer (NOT part of the prompt): {row['answer']}\n")
        (args.out/'preview.txt').write_text(''.join(preview),encoding='utf-8')
        manifest = {'seed':args.seed,'task':'balanced nationality-only context reading',
                    'summary':summary,'tokenizer_sha256':sha256(tokenizer_path),'source_hashes':source_hashes,
                    'output_hashes':{n:sha256(args.out/n) for n in ('train.jsonl','validation.jsonl','preview.txt')},
                    'checks':{'split_ids_disjoint':True,'existing_id_overlap':False,'only_country_cell_changes':True,
                              'strict_tokenizer_encoding':True,'no_truncation':True},
                    'limitations':'Simplified one-field tabular task; paired alternatives are not independent players. No model trained.'}
        (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))
    print('PASS: balanced A/B/C, separate split IDs, no existing ID overlap, matched one-cell triplets, tokenizer and context checks.')
    print(f"Files: {args.out}\nInspect preview.txt before training. No training was run.")


if __name__=='__main__':
    main()
