"""Local 20-case normalized-answer explanation/1024 development run. Never collects panels."""
import argparse
from copy import deepcopy
import importlib.util
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

from prompt_fragility import inference
from prompt_fragility.generate import with_response_format, validate_manifest, RESPONSE_INSTRUCTIONS
from prompt_fragility.io import digest, file_digest, read_json, read_jsonl, write_json, write_jsonl, load_config
from prompt_fragility.paired_pilot import immutable_json, memory_snapshot, verify_direct
from prompt_fragility.validation import load_verified_manifest

BASELINE = Path('runs/mps_paired_2026-11-14')
OLD_DIRECTORIES = [BASELINE, Path('runs/colab_pilot_2026-11-02'), Path('runs/mps_bounded_2026-11-14')]
BASE_RESPONSE_SHA = 'a13346018133b0ae58f59f9fc42d82460bfa6ce6f7ebfd964e6ba859061da727'


def code_files():
    return [Path(__file__), Path('scripts/report_normalized_pilot.py'), Path('tests/test_answer_readout.py'), Path('docs/ANSWER_READOUT_V1.md')] + sorted(Path('src/prompt_fragility').glob('*.py'))


def code_hash():
    return digest({str(p.relative_to(Path.cwd())) if p.is_absolute() else str(p): file_digest(p)
                   for p in code_files()})


def old_hashes():
    return {str(p):file_digest(p) for folder in OLD_DIRECTORIES for p in sorted(folder.rglob('*')) if p.is_file()}


def prepare(root):
    if any(root.resolve().is_relative_to(x.resolve()) for x in OLD_DIRECTORIES):
        raise ValueError('A new run directory is required')
    baseline = BASELINE/'explanation_512'
    if file_digest(baseline/'responses.jsonl') != BASE_RESPONSE_SHA:
        raise ValueError('Previous 20-case responses changed')
    source_rows=read_jsonl(baseline/'responses.jsonl')
    old=read_jsonl(baseline/'manifest.jsonl')
    assert len(source_rows)==20 and all(x['family']=='original' for x in source_rows)
    new=deepcopy(old)
    validation=validate_manifest(new)
    for a,b in zip(old,new):
        assert {k:v for k,v in a.items() if k not in ('prompt','response_format')} == {
            k:v for k,v in b.items() if k not in ('prompt','response_format')}
    config=read_json(baseline/'config.json')
    config.pop('config_hash',None)
    config['dataset']['response_format']='explanation'
    config['model']['max_new_tokens']=1024
    config['inference']['answer_readout']=inference.NORMALIZED
    config['pilot_development']={'arm':'explanation_1024_normalized_v1','originals_only':True,
        'source_response_sha256':BASE_RESPONSE_SHA,'repeat_atol':1e-3,'repeat_rtol':1e-3,
        'scope':'20 development originals only; no confirmation, variants, or extra repeat generations'}
    assert config['model']['max_new_tokens']==1024 and config['model']['device']=='mps'
    config['config_hash']=digest(config)
    immutable_json(root/'config.json',config)
    if (root/'manifest.jsonl').exists():
        if read_jsonl(root/'manifest.jsonl')!=new: raise ValueError('Prepared manifest changed')
    else: shutil.copyfile(baseline/'manifest.jsonl',root/'manifest.jsonl')
    if file_digest(root/'manifest.jsonl') != file_digest(baseline/'manifest.jsonl'):
        raise ValueError('The prompt manifest must remain byte-identical to the earlier explanation run')
    immutable_json(root/'manifest_validation.json',validation)
    spec={'date':'2026-11-20','response_instruction':RESPONSE_INSTRUCTIONS['explanation'],
        'readout_policy':inference.NORMALIZED,
        'readout_rule_sha256':file_digest(Path('docs/ANSWER_READOUT_V1.md')),
        'manifest_sha256':file_digest(root/'manifest.jsonl'),'config_hash':config['config_hash'],
        'source_ids':[r['source_id'] for r in source_rows], 'code_hash':code_hash(),
        'old_result_hashes':old_hashes(), 'gates':{'normalized_readable_outputs':18,
            'correct_originals':10,'correct_gold_labels':['YES','NO']},
        'compliance_definition':'Normalized reading determines eligibility. Unchanged strict final-line parsing is reported separately, not a pass requirement. Exactly one whitelisted explicit answer field is required; truncation, bare labels and multiple fields fail.',
        'approval_scope':'Author approved normalized reading and exactly these twenty original explanation prompts at 1024 tokens on local MPS. No other generations, rewrite panels or uploads.',
        'rule_document':'docs/ANSWER_READOUT_V1.md',
        'comparisons':'Earlier results on the same development cases; not a newly randomized concurrent comparison.',
        'uploads_authorized':False,'confirmation_authorized':False}
    immutable_json(root/'development_spec.json',spec)
    checker_spec=importlib.util.spec_from_file_location('standalone_checker','private_validation/checker.py')
    checker=importlib.util.module_from_spec(checker_spec);checker_spec.loader.exec_module(checker)
    mismatches=[r['record_id'] for r in new if checker.check_problem(r['ast'])['answer']!=r['gold']]
    if mismatches: raise ValueError(f'Checker mismatches: {mismatches}')
    immutable_json(root/'checker_validation.json',{'records':len(new),'label_mismatches':0,
        'scope':'Standalone checker agreement only; not a new human-review attestation.'})
    for p in code_files():
        relative=p.relative_to(Path.cwd()) if p.is_absolute() else p
        target=root/'source_snapshot'/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            assert file_digest(p)==file_digest(target)
        else: shutil.copyfile(p,target)
    return {'status':'prepared','originals':20,'manifest_sha256':spec['manifest_sha256']}


def inputs(root):
    spec=read_json(root/'development_spec.json')
    if spec['code_hash']!=code_hash(): raise ValueError('Frozen execution code changed')
    config=load_config(root/'config.json')
    if config['config_hash']!=spec['config_hash']: raise ValueError('Frozen configuration changed')
    records,_=load_verified_manifest(root/'manifest.jsonl',spec['manifest_sha256'])
    originals=[r for r in records if r['family']=='original']
    if len(originals)!=20 or [r['source_id'] for r in originals]!=spec['source_ids']:
        raise ValueError('Expected the exact same 20 originals in order')
    rows=inference.validate_saved_responses(config,records,root) if (root/'runtime.json').exists() else []
    if any(r['family']!='original' for r in rows): raise ValueError('Unexpected rewrite responses')
    return spec,config,records,rows


def run(root,total):
    if total not in (4,20): raise ValueError('Only four-case preflight or twenty-case completion is allowed')
    spec,config,records,rows=inputs(root)
    if len(rows)>=total: return {'status':'requested_prefix_complete','records':len(rows)}
    if total==20 and not read_json(root/'preflight_review.json')['passed']:
        raise ValueError('Preflight technical checks must pass first')
    import torch
    torch.manual_seed(config['inference']['seed'])
    np.random.seed(config['inference']['seed'])
    torch.use_deterministic_algorithms(False)
    start=time.perf_counter()
    engine=inference._HFBackend(config)
    session={'model_load_s':time.perf_counter()-start,'initial_records':len(rows),
        'started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        'power':subprocess.check_output(['pmset','-g','batt'],text=True),
        'initial_memory':memory_snapshot(torch),'memory_samples':[]}
    path=root/f'session_from_{len(rows):02d}.json'
    write_json(path,session)
    for i in range(len(rows),total):
        result=inference.run_inference(config,records,root,max_records=1,originals_only=True,_shared_engine=engine)
        row=read_jsonl(root/'responses.jsonl')[-1]
        if result['new_records']!=1 or row['source_id']!=spec['source_ids'][i]:
            raise ValueError('Original-only schedule changed')
        session['memory_samples'].append({'case':i+1,**memory_snapshot(torch)})
        session.update(completed_records=i+1,invocation_wall_s=time.perf_counter()-start)
        write_json(path,session)
        print({'case':i+1,'answer':row['answer'],'gold':row['gold'],'correct':row['correct'],
               'strict_correct':row['readouts'][inference.STRICT]['correct'],
               'truncated':row['truncated'],'tokens':row['output_tokens'],'generation_s':row['elapsed_s']},flush=True)
    return {'status':'originals_complete' if total==20 else 'preflight_complete','records':total}


def verify(root,preflight):
    _,config,_,rows=inputs(root)
    if len(rows)!=(4 if preflight else 20): raise ValueError('Unexpected verification prefix length')
    engine=inference._HFBackend(config)
    checks=[]
    for row in rows:
        with np.load(root/row['feature_path'],allow_pickle=False) as features:
            checks.append(verify_direct(engine,row,features))
    result={'passed':not any(r['status']=='failed' for r in checks), 'checks':checks,
        'valid_records_checked':sum(r['status']=='passed' for r in checks),
        'labels_verified':sorted({r['answer'] for r in checks if r['status']=='passed'}),
        'scope':'Technical forward checks only. Missing valid outputs leave answer alignment unverified.',
        'new_generations':0}
    write_json(root/('preflight_review.json' if preflight else 'direct_forward_checks.json'),result)
    return {k:v for k,v in result.items() if k!='checks'}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','run','verify'])
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--total',type=int,default=4)
    p.add_argument('--preflight',action='store_true')
    args=p.parse_args()
    result=prepare(args.run) if args.action=='prepare' else (
        run(args.run,args.total) if args.action=='run' else verify(args.run,args.preflight))
    print(result,flush=True)
