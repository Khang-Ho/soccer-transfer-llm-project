"""Change one CSV cell while holding the model, query and decoding fixed."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import torch

from src.modeling.input_pipeline import CharacterTokenizer
from src.modeling.transformer import ModelConfig, RecallTransformer


def change_nationality(prompt, nationality):
    if nationality not in ('Testland A', 'Testland B', 'Testland C'):
        raise ValueError('This probe supports only the three known nationality values')
    lines = prompt.splitlines(keepends=True)
    header = next(csv.reader([lines[0]]))
    original = next(csv.reader([lines[1]]))
    index = header.index('Country of Citizenship')
    if len(header) != len(original):
        raise ValueError('Malformed tabular record')
    modified = list(original)
    modified[index] = nationality
    ending = '\r\n' if lines[1].endswith('\r\n') else '\n'
    def serialize(row):
        buffer = io.StringIO(newline='')
        csv.writer(buffer, lineterminator=ending).writerow(row)
        return buffer.getvalue()
    # Refuse noncanonical input rather than silently reformatting unrelated cells.
    if serialize(original) != lines[1]:
        raise ValueError('CSV row would change formatting; cannot isolate the cell')
    lines[1] = serialize(modified)
    result = ''.join(lines)
    if len(result) != len(prompt):
        raise ValueError('Probe must preserve character positions and input length')
    assert result.split('|field=')[-1] == prompt.split('|field=')[-1]
    return result


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('checkpoints/context_only_run2'))
    parser.add_argument('--out', type=Path, default=Path('experiments/results/nationality_cell_probe_run2.json'))
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a new output path to preserve prior evidence')
    torch.set_num_threads(2)
    path = args.run/'model.pth'
    checkpoint_hash = digest(path)
    saved = torch.load(path,map_location='cpu',weights_only=True)
    model = RecallTransformer(ModelConfig(**saved['model_config'])).eval()
    model.load_state_dict(saved['state_dict'])
    tokenizer = CharacterTokenizer.load(args.run/'tokenizer.json')
    config = json.loads((args.run/'config.json').read_text(encoding='utf-8'))
    predictions_path = args.run/'predictions.jsonl'
    rows = [json.loads(line) for line in predictions_path.read_text(encoding='utf-8').splitlines()]
    candidates = [r for r in rows if r['split']=='validation' and r['structure']=='tabular'
                  and r['target_field']=='Country of Citizenship' and r['player_id']==900000000]
    if len(candidates)!=1:
        raise ValueError('Expected exactly one preselected validation prompt')
    source = candidates[0]
    max_tokens = config['arguments']['max_new_tokens']
    def generate(prompt):
        ids = tokenizer.encode(prompt,bos=True,strict=True)
        generated = model.generate(ids,max_new_tokens=max_tokens)
        return {'prediction':tokenizer.decode(generated['token_ids']),
                'token_ids':generated['token_ids'],'stop_reason':generated['stop_reason']}
    baseline = generate(source['prompt'])
    if (baseline['prediction'],baseline['stop_reason']) != (source['prediction'],source['stop_reason']):
        raise RuntimeError('Original output not reproduced; stop before interpreting edits')
    results = []
    for value in ('Testland A','Testland B','Testland C'):
        prompt = change_nationality(source['prompt'],value)
        output = generate(prompt)
        results.append({'nationality_cell':value,'expected_answer':value,'prompt':prompt,
                        'input_tokens':len(tokenizer.encode(prompt,bos=True)),**output,
                        'correct':output['prediction']==value and output['stop_reason']=='eos'})
    assert change_nationality(source['prompt'],'Testland C') == source['prompt']
    assert len({r['input_tokens'] for r in results})==1
    assert digest(path)==checkpoint_hash
    evidence = {'checkpoint':str(path),'checkpoint_sha256':checkpoint_hash,
                'predictions_sha256':digest(predictions_path),
                'tokenizer_sha256':digest(args.run/'tokenizer.json'),
                'torch_version':torch.__version__,'device':'cpu','threads':2,
                'decode':{'method':'greedy','max_new_tokens':max_tokens},
                'source_player_id':source['player_id'],'source_transfer_date':source['transfer_date'],
                'original_prediction_reproduced':True,'weights_unchanged':True,
                'results':results,'correct':sum(r['correct'] for r in results),'total':3,
                'limitation':'One checkpoint, one record, one field and one format; not an independent test set or a causal claim about all internal representations.'}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(evidence,indent=2),encoding='utf-8')
    for r in results:
        print(json.dumps({k:r[k] for k in ('nationality_cell','prediction','stop_reason','correct','input_tokens')}),flush=True)
    print(f'Original output reproduced; no training; evidence saved to {args.out}')


if __name__=='__main__':
    main()
