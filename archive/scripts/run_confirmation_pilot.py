"""Frozen local confirmation: eighty unused originals, then complete eligible panels."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

from prompt_fragility import inference
from prompt_fragility.generate import validate_manifest, with_response_format
from prompt_fragility.io import digest, file_digest, load_config, read_json, read_jsonl, write_json, write_jsonl
from prompt_fragility.paired_pilot import immutable_json, memory_snapshot, verify_direct
from prompt_fragility.validation import load_verified_manifest

BASE = Path('runs/mps_normalized_1024_2026-11-20')
REPEAT = Path('runs/mps_repeat_2026-11-20')
FULL = Path('dist/colab_pilot_2026-11-02/upload/manifest.jsonl')
FULL_SHA = 'b6d374d1e550e3ac140af608de12ae4150de560ac6143942997fabda6c097fa7'
OLD_DIRS = [Path('runs/colab_pilot_2026-11-02'), Path('runs/mps_paired_2026-11-14'),
            Path('runs/mps_bounded_2026-11-14'), BASE, REPEAT]


def protected_hashes():
    return {str(p):file_digest(p) for folder in OLD_DIRS for p in sorted(folder.rglob('*')) if p.is_file()}


def code_files():
    return [Path(__file__),Path('tests/test_confirmation_pilot.py'),Path('docs/CONFIRMATION_PLAN_2026-11-20.md')] + sorted(Path('src/prompt_fragility').glob('*.py'))


def code_hash():
    return digest({str(p.relative_to(Path.cwd())) if p.is_absolute() else str(p):file_digest(p) for p in code_files()})


def select_unused(full, development):
    originals=[r for r in full if r['family']=='original']
    old_ids={r['source_id'] for r in development}
    old_structures={r['structure_id'] for r in development}
    if len(originals)!=100 or len(old_ids)!=20 or len(old_structures)!=20:
        raise ValueError('Expected the fixed hundred groups and twenty development groups')
    chosen=[r for r in originals if r['source_id'] not in old_ids]
    if len(chosen)!=80 or any(r['structure_id'] in old_structures for r in chosen):
        raise ValueError('Confirmation must have eighty distinct unused structures')
    ids={r['source_id'] for r in chosen}
    records=[r for r in full if r['source_id'] in ids]
    if len(records)!=1040:
        raise ValueError('Eighty complete thirteen-record groups are required')
    return records


def prepare(root):
    if any(root.resolve().is_relative_to(p.resolve()) for p in OLD_DIRS):
        raise ValueError('A separate new run directory is required')
    if not read_json(BASE/'summary.json')['development_pass'] or not read_json(REPEAT/'summary.json')['stable']:
        raise ValueError('Development and repeat checks must pass first')
    for p in Path('src/prompt_fragility').glob('*.py'):
        if file_digest(p)!=file_digest(BASE/'source_snapshot'/p):
            raise ValueError('The validated production implementation changed')
    full,_=load_verified_manifest(FULL,FULL_SHA)
    previous=read_jsonl(BASE/'responses.jsonl')
    selected=select_unused(full,previous)
    records=with_response_format(selected,'explanation')
    for a,b in zip(selected,records):
        if a['prompt']!=b['prompt'] or {k:v for k,v in b.items() if k!='response_format'}!={k:v for k,v in a.items() if k!='response_format'}:
            raise ValueError('Original reviewed question content changed')
    sources=[r for r in records if r['family']=='original']
    ids={r['source_id'] for r in sources}
    seen=[]
    for path in Path('runs').rglob('responses.jsonl'):
        if path.is_relative_to(root):
            continue
        for row in read_jsonl(path):
            if row.get('synthetic') is False and row.get('source_id') in ids:
                seen.append(str(path))
    if seen:
        raise ValueError(f'Confirmation outcomes already exist elsewhere: {set(seen)}')
    config=read_json(BASE/'config.json')
    config.pop('config_hash',None)
    config['dataset']['candidates']=80
    config['pilot_development']={'arm':'explanation_1024_normalized_v1','originals_only':False,
        'scope':'Unused eighty pilot originals and all twelve variants for each correct original; no main study',
        'repeat_atol':1e-3,'repeat_rtol':1e-3}
    config['config_hash']=digest(config)
    immutable_json(root/'config.json',config)
    if (root/'manifest.jsonl').exists():
        if read_jsonl(root/'manifest.jsonl')!=records:
            raise ValueError('Prepared confirmation questions changed')
    else:
        write_jsonl(root/'manifest.jsonl',records)
    immutable_json(root/'manifest_validation.json',validate_manifest(records))
    spec={'date':'2026-11-20','full_reviewed_manifest_sha256':FULL_SHA,
        'manifest_sha256':file_digest(root/'manifest.jsonl'),'config_hash':config['config_hash'],
        'source_ids':[r['source_id'] for r in sources],'development_source_ids':[r['source_id'] for r in previous],
        'code_hash':code_hash(),'old_result_hashes':protected_hashes(),
        'model_settings':config['model'],'inference_settings':config['inference'],
        'original_count':80,'variants_per_eligible_source':12,'maximum_experimental_answers':1040,
        'gates':{'readable_originals':76,'positive_groups':10,'negative_groups':10,
                 'conservative_joint_quota_probability':.9,'time_headroom':1.25},
        'collection':'All eighty originals first; all twelve variants of each correct original second. Complete panels even after a failure. Never pool development answers into confirmation rates.',
        'author_scope':'Local M5 Pro execution of the eighty unused originals and eligible rewrites, followed by a main-feasibility assessment. No main data or upload authorized.',
        'uploads_authorized':False,'main_authorized':False}
    immutable_json(root/'confirmation_spec.json',spec)
    # Recheck the actual English and exact logic using the existing standalone
    # audit. Do not create a new statement of human review.
    sys.path.insert(0,str(Path('private_validation').resolve()))
    from review_pilot import audit
    semantic=audit(root/'manifest.jsonl')
    semantic['scope']='Automated verification of an unchanged-content subset of the previously reviewed manifest; not a new human-review statement.'
    immutable_json(root/'semantic_validation.json',semantic)
    for p in code_files():
        rel=p.relative_to(Path.cwd()) if p.is_absolute() else p
        dest=root/'source_snapshot'/rel
        dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():
            if file_digest(dest)!=file_digest(p):
                raise ValueError('Prepared code copy changed')
        else:
            shutil.copyfile(p,dest)
    return {'prepared':True,'originals':80,'all_manifest_records':len(records),
            'gold_counts':dict(Counter(r['gold'] for r in sources)),
            'old_files_protected':len(spec['old_result_hashes'])}


def inputs(root):
    spec=read_json(root/'confirmation_spec.json')
    if spec['code_hash']!=code_hash():
        raise ValueError('Frozen confirmation execution code changed')
    config=load_config(root/'config.json')
    if config['config_hash']!=spec['config_hash']:
        raise ValueError('Frozen configuration changed')
    records,_=load_verified_manifest(root/'manifest.jsonl',spec['manifest_sha256'])
    if [r['source_id'] for r in records if r['family']=='original']!=spec['source_ids']:
        raise ValueError('Confirmation source identities changed')
    rows=inference.validate_saved_responses(config,records,root) if (root/'runtime.json').exists() else []
    return spec,config,records,rows


def status(root,verify=False):
    rows=inputs(root)[3] if verify else inference._read_responses(root/'responses.jsonl')[0]
    originals=[r for r in rows if r['family']=='original']
    panels=[r for r in rows if r['family']!='original']
    grouped={}
    for r in panels:
        grouped.setdefault(r['source_id'],[]).append(r)
    complete=[g for g in grouped.values() if len(g)==12]
    positive=sum(any(not r['correct'] for r in g) for g in complete)
    return {'originals_saved':len(originals),'readable_originals':sum(r['answer'] is not None for r in originals),
        'correct_originals':sum(r['correct'] for r in originals),'truncated_originals':sum(r['truncated'] for r in originals),
        'rewrite_answers_saved':len(panels),'required_rewrite_answers':12*sum(r['correct'] for r in originals) if len(originals)==80 else None,
        'complete_rewrite_groups':len(complete),'groups_with_failure':positive,'groups_without_failure':len(complete)-positive,
        'saved_generation_s':sum(r['elapsed_s'] for r in rows)}


def next_chunk(stage, original_count, panel_count, correct_count):
    if stage=='originals':
        if panel_count:
            raise ValueError('Original stage cannot resume after panels started')
        return min(10,80-original_count)
    if original_count!=80:
        raise ValueError('All eighty originals must finish before rewritten questions')
    remaining=12*correct_count-panel_count
    if remaining<0:
        raise ValueError('Too many rewritten answers')
    return min(12-panel_count%12,remaining)


def run(root,stage):
    spec,config,records,rows=inputs(root)
    summary=status(root)
    chunk=next_chunk(stage,summary['originals_saved'],summary['rewrite_answers_saved'],summary['correct_originals'])
    if chunk==0:
        return {'status':'requested_stage_complete','stage':stage,**summary}
    if stage=='panels' and not read_json(root/'original_measurement_checks.json')['passed']:
        raise ValueError('Original measurement checks must pass before panel collection')
    import torch
    torch.manual_seed(config['inference']['seed'])
    np.random.seed(config['inference']['seed'])
    torch.use_deterministic_algorithms(config['inference']['deterministic_algorithms'])
    start=time.perf_counter()
    engine=inference._HFBackend(config)
    recorded=inference._environment('hf','mps')
    if recorded!=read_json(BASE/'runtime.json')['environment']:
        raise ValueError('The validated execution environment changed')
    session={'stage':stage,'initial_records':len(rows),'model_load_s':time.perf_counter()-start,
        'process_id':os.getpid(),'started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        'power':subprocess.check_output(['pmset','-g','batt'],text=True),
        'initial_memory':memory_snapshot(torch),'memory_samples':[]}
    path=root/f'session_{stage}_from_{len(rows):04d}_{os.getpid()}.json'
    write_json(path,session)
    while chunk:
        result=inference.run_inference(config,records,root,max_records=chunk,originals_only=False,_shared_engine=engine)
        if result['new_records']!=chunk:
            raise ValueError('The expected confirmation chunk did not finish')
        summary=status(root)
        session['memory_samples'].append({**summary,**memory_snapshot(torch)})
        session.update(completed_records=summary['originals_saved']+summary['rewrite_answers_saved'],wall_s=time.perf_counter()-start)
        write_json(path,session)
        print(summary,flush=True)
        chunk=next_chunk(stage,summary['originals_saved'],summary['rewrite_answers_saved'],summary['correct_originals'])
    return {'status':'requested_stage_complete','stage':stage,**summary}


def verify_originals(root):
    _,config,_,rows=inputs(root)
    originals=[r for r in rows if r['family']=='original']
    if len(originals)!=80:
        raise ValueError('All eighty originals are required')
    engine=inference._HFBackend(config)
    checks=[]
    for r in originals:
        with np.load(root/r['feature_path'],allow_pickle=False) as features:
            checks.append(verify_direct(engine,r,features))
    result={'passed':not any(c['status']=='failed' for c in checks),
        'readable_originals_checked':sum(c['status']=='passed' for c in checks),
        'unreadable_originals':sum(c['status']=='not_applicable_invalid_output' for c in checks),
        'labels_verified':sorted({c['answer'] for c in checks if c['status']=='passed'}),
        'checks':checks,'new_generations':0,'scope':'Independent recalculation using saved answers; not a new human-review statement.'}
    if any(r['correct'] for r in originals) and not result['readable_originals_checked']:
        result['passed']=False
    write_json(root/'original_measurement_checks.json',result)
    write_json(root/'original_stage_summary.json',status(root,verify=True))
    return {k:v for k,v in result.items() if k!='checks'}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','run','status','verify-originals'])
    p.add_argument('--run',required=True,type=Path)
    p.add_argument('--stage',choices=['originals','panels'],default='originals')
    args=p.parse_args()
    if args.action=='prepare': result=prepare(args.run)
    elif args.action=='run': result=run(args.run,args.stage)
    elif args.action=='verify-originals': result=verify_originals(args.run)
    else: result=status(args.run)
    print(result,flush=True)
