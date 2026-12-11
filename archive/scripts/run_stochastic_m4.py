"""Authorized fixed m4 increment: inherit m2, append exactly 256 labels, stop."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import uuid

from prompt_fragility import inference as legacy
from prompt_fragility.io import digest, file_digest, read_json, read_jsonl, write_json, write_jsonl
from prompt_fragility.stochastic_design import build_schedule, measurement_summary, stage_rows, validate_config
from prompt_fragility.stochastic_runner import collect, load_rows, preflight_checks
from prompt_fragility.execution_v2.backend import LabelOnlyBackend
from prompt_fragility.execution_v2.budget import BudgetSession, bounded_child, summary as budget_summary

REPO = Path(__file__).resolve().parents[1]
SOURCE = REPO/'runs/stochastic_pilot_2026-11-21'
VALIDATION = REPO/'runs/efficiency_validation_2026-11-22'
LEDGER = REPO/'private_validation/study_budget_v2.json'
DEFAULT_RUN = REPO/'runs/stochastic_m4_2026-11-22'
# Full immutable identity, kept explicit rather than inferred from a mutable file.
SOURCE_PACKAGE = '1c47e03b9f5c2da0441c1e99d78b07629b87a92d5b8ea5dc31da4de372aa8dcb'
VALIDATION_PACKAGE = '236c9dc4914042de1673f54633352751cdbb0faefcae58ab27d940ccd1c8b150'


def code_hashes():
    files = [Path(__file__), *sorted((REPO/'src/prompt_fragility').rglob('*.py'))]
    return {str(p.relative_to(REPO)):file_digest(p) for p in files}


def verify_files(root,files):
    pairs = files.items() if isinstance(files,dict) else ((r['path'],r['sha256']) for r in files)
    for relative,expected in pairs:
        if file_digest(Path(root)/relative)!=expected:
            raise ValueError(f'Historical or frozen file changed: {relative}')


def fixed_schedule(pool, seed):
    schedule = stage_rows(build_schedule(pool, seed), 'm4')
    extra = schedule[280:]
    if len(schedule) != 536 or len(extra) != 256:
        raise ValueError('Require exactly 280 inherited and 256 additional records')
    groups = {r['structure_id'] for r in schedule}
    if len(groups) != 16 or {r['split'] for r in schedule} != {'pilot'}:
        raise ValueError('Only the sixteen original pilot structures are authorized')
    for group in groups:
        part = [r for r in extra if r['structure_id']==group]
        if (any(r['role']!='measurement' or r['level']!=4 for r in part)
                or Counter((r['block'],r['family']) for r in part) != {
                    (b,f):2 for b in ('A','B') for f in ('original','reorder','rename','template')}):
            raise ValueError('Unbalanced or unauthorized m4 increment')
    return schedule


def verified_reference():
    original = read_json(SOURCE/'pilot_spec.json')
    if (original['package_hash'] != SOURCE_PACKAGE or original['package_hash'] != digest(
            {k:v for k,v in original.items() if k!='package_hash'})):
        raise ValueError('Historical package identity changed')
    for path, sha in original['files'].items():
        if file_digest(SOURCE/path) != sha:
            raise ValueError(f'Historical prepared input changed: {path}')
    for path, sha in original['code_hashes'].items():
        if file_digest(REPO/path) != sha:
            raise ValueError(f'Historical scientific code changed: {path}')
    completed = read_json(SOURCE/'RESULT_MANIFEST.json')
    verify_files(SOURCE,completed['files'])
    check = read_json(VALIDATION/'validation_spec.json')
    result = read_json(VALIDATION/'analysis.json')
    if check['package_hash'] != VALIDATION_PACKAGE or not result['validation_passed']:
        raise ValueError('Completed lean-path validation is required')
    manifest = read_json(VALIDATION/'RESULT_MANIFEST.json')
    verify_files(VALIDATION,manifest['files'])
    # New scripts outside src are allowed; the validated backend files must match.
    for path,sha in check['code_hashes'].items():
        if file_digest(REPO/path)!=sha:
            raise ValueError(f'Validated execution implementation changed: {path}')
    config = validate_config(read_json(SOURCE/'config.json'))
    pool = read_jsonl(SOURCE/'pool.jsonl')
    schedule = fixed_schedule(pool,config['measurement']['seed'])
    if schedule != read_jsonl(SOURCE/'schedule.jsonl')[:536]:
        raise ValueError('Increment must reuse the originally frozen future schedule')
    rows = load_rows(SOURCE,schedule,config)
    if len(rows)!=280 or any(r['synthetic'] for r in rows) or not preflight_checks(rows,SOURCE)['passed']:
        raise ValueError('Complete real m2 records and engineering checks are required')
    if measurement_summary(schedule,rows,2)['H1_measurement_gate']['passed']:
        raise ValueError('m2 already passed; additional repetitions are not needed')
    return config,pool,schedule,rows


def prefix_guard(root, spec):
    root = Path(root)
    raw = (root/'responses.jsonl').read_bytes()
    if hashlib.sha256(raw[:spec['inherited_prefix_bytes']]).hexdigest()!=spec['inherited_prefix_sha256']:
        raise ValueError('Inherited response prefix changed')


def validated_rows(root,schedule,config,spec,*,repair=False,production=True):
    prefix_guard(root,spec)
    rows = load_rows(root,schedule,config,allow_partial=True)
    if len(rows)<280:
        raise ValueError('Inherited records are missing')
    if production and any(r['synthetic'] for r in rows):
        raise ValueError('Synthetic records cannot enter real calibration')
    for row in rows[280:]:
        if (row.get('measurement_diagnostics')!='not_collected_label_only_v2'
                or row['observables']!={} or row['token_alignment'] is not None
                or row['feature_path'] is not None or row.get('validation_only',False)
                or any(row['feature_costs'][k]!=0 for k in ('prompt_s','answer_s','confidence_s'))):
            raise ValueError('Unexpected feature or validation data in m4 labels')
    if repair:
        rows = load_rows(root,schedule,config,repair=True)
    return rows


def prepare(root):
    if root.exists() and any(root.iterdir()):
        raise ValueError('Prepare a new directory; never replace results')
    config,pool,schedule,rows = verified_reference()
    root.mkdir(parents=True,exist_ok=True)
    protected = {str(p):file_digest(p) for base in ('runs','dist') for p in sorted((REPO/base).rglob('*'))
                 if p.is_file() and '__pycache__' not in p.parts}
    protected.update(read_json(REPO/'private_validation/efficiency_before_2026-11-22.json'))
    write_json(root/'protected_prior_files.json',protected)
    ledger_before=read_json(LEDGER)
    if ledger_before['sessions'] and ledger_before['sessions'][-1]['status']=='active':
        ledger_before['preparation_reservation_session_id']=ledger_before['sessions'][-1]['session_id']
        ledger_before['sessions']=ledger_before['sessions'][:-1]
    write_json(root/'ledger_before.json',ledger_before)
    for name in ('config.json','pool.jsonl','case_list.json','excluded_from_main.json'):
        shutil.copyfile(SOURCE/name,root/name)
    shutil.copyfile(SOURCE/'runtime.json',root/'reference_runtime.json')
    shutil.copyfile(SOURCE/'responses.jsonl',root/'inherited_responses.jsonl')
    shutil.copyfile(SOURCE/'responses.jsonl',root/'responses.jsonl')
    for row in rows:
        if row['feature_path']:
            path = root/row['feature_path'];path.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(SOURCE/row['feature_path'],path)
    write_jsonl(root/'schedule.jsonl',schedule)
    write_jsonl(root/'additional_schedule.jsonl',schedule[280:])
    write_json(root/'execution.json',{
        'workflow':'signed-degradation-m4-extension-v2','source_package_hash':SOURCE_PACKAGE,
        'validated_backend_package_hash':VALIDATION_PACKAGE,'scientific_config_hash':config['config_hash'],
        'inherited_answers':280,'additional_answers':256,'combined_measurement_answers':512,
        'structures':16,'target_level':4,'backend':'LabelOnlyBackend',
        'budget_ledger':str(LEDGER),'budget_scope':'calibration','planning_scope_s':12600,
        'planning_target_s':216000,'hard_cap_s':234000,'main_authorized':False,
        'm8_authorized':False,'uploads_authorized':False,
        'scientific_config_budget_fields':'Historical provenance only; version-two ledger governs execution.'})
    write_json(root/'reference_evidence.json',{
        'source_responses_sha256':file_digest(SOURCE/'responses.jsonl'),
        'source_result_manifest_sha256':file_digest(SOURCE/'RESULT_MANIFEST.json'),
        'validation_result_manifest_sha256':file_digest(VALIDATION/'RESULT_MANIFEST.json'),
        'validated_equivalence':True,'validated_speedup':False,
        'prior_noise_ratio':measurement_summary(schedule,rows,2)['H1_measurement_gate']['ratio']})
    for relative in code_hashes():
        dest = root/'source_snapshot'/relative;dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(REPO/relative,dest)
    test = REPO/'tests/test_stochastic_m4.py'
    if test.exists():
        dest=root/'source_snapshot/tests'/test.name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(test,dest)
    program = REPO/'private_validation/m4_program_checks.json'
    if program.exists():shutil.copyfile(program,root/'program_checks.json')
    spec = {'schema_version':1,'code_hashes':code_hashes(),
            'files':{str(p.relative_to(root)):file_digest(p) for p in sorted(root.rglob('*'))
                     if p.is_file() and p!=root/'responses.jsonl'},
            'config_hash':config['config_hash'],'inherited_prefix_bytes':(SOURCE/'responses.jsonl').stat().st_size,
            'inherited_prefix_sha256':file_digest(SOURCE/'responses.jsonl'),
            'additional_answers':256,'main_authorized':False,'m8_authorized':False,'uploads_authorized':False}
    spec['package_hash']=digest(spec)
    write_json(root/'extension_spec.json',spec)
    return {'package_hash':spec['package_hash'],'inherited_answers':280,'new_answers':0,'scheduled_new_answers':256}


def inputs(root):
    spec=read_json(root/'extension_spec.json')
    if spec['package_hash']!=digest({k:v for k,v in spec.items() if k!='package_hash'}):
        raise ValueError('Extension specification changed')
    if spec['code_hashes']!=code_hashes():raise ValueError('Execution code changed after freeze')
    for path,sha in spec['files'].items():
        if file_digest(root/path)!=sha:raise ValueError(f'Frozen file changed: {path}')
    config=validate_config(read_json(root/'config.json'))
    schedule=read_jsonl(root/'schedule.jsonl')
    if config['config_hash']!=spec['config_hash'] or schedule!=fixed_schedule(read_jsonl(root/'pool.jsonl'),config['measurement']['seed']):
        raise ValueError('Scientific configuration or schedule changed')
    return spec,config,schedule


def status(root):
    spec,config,schedule=inputs(root)
    rows=validated_rows(root,schedule,config,spec)
    return {'package_hash':spec['package_hash'],'inherited_answers':280,'new_answers':len(rows)-280,
            'target_new_answers':256,'complete':len(rows)==536,
            'interrupted_tail_pending':legacy._read_responses(root/'responses.jsonl')[1] is not None,
            'budget':budget_summary(LEDGER),'main_started':False,'m8_started':False,'uploads':0}


def worker(root,deadline,token):
    if not token or token!=os.environ.get('FRAGILITY_M4_WORKER_TOKEN'):
        raise ValueError('Worker must run through the authorized budget wrapper')
    spec,config,schedule=inputs(root)
    rows=validated_rows(root,schedule,config,spec,repair=True)
    if len(rows)==536:return {'new_records':0,'stage_complete':True}
    import torch
    torch.use_deterministic_algorithms(False)
    environment=legacy._environment('hf','mps')
    reference=read_json(root/'reference_runtime.json')
    if environment!=reference['environment']:raise ValueError('Runtime environment changed')
    identity={'environment':environment,'config_hash':config['config_hash'],'schedule_hash':digest(schedule),
              'code_hashes':code_hashes(),'execution':'fixed-m4-label-only-v2'}
    path=root/'runtime.json';runtime=read_json(path) if path.exists() else {**identity,'sessions':[]}
    if any(runtime[k]!=v for k,v in identity.items()):raise ValueError('Resume identity changed')
    start=time.monotonic();engine=LabelOnlyBackend(config);engine.deadline=deadline
    if engine.fingerprint!=reference['backend_fingerprint']:raise ValueError('Model/tokenizer fingerprint changed')
    engine.warmup()
    runtime['sessions'].append({'pid':os.getpid(),'initial_records':len(rows),'loading_and_warmup_s':time.monotonic()-start})
    write_json(path,runtime)
    result=collect(config,schedule,root,'m4',engine,deadline=deadline)
    verified=validated_rows(root,schedule,config,spec)
    runtime['sessions'][-1].update(result,worker_wall_s=time.monotonic()-start)
    write_json(path,runtime)
    return {**result,'total_new_answers':len(verified)-280}


def run(root,approved,package_hash,session_s):
    spec,config,schedule=inputs(root)
    auth=read_json(root/'AUTHORIZATION.json') if (root/'AUTHORIZATION.json').exists() else {}
    if (not approved or package_hash!=spec['package_hash'] or auth.get('package_hash')!=spec['package_hash']
            or auth.get('additional_answers')!=256 or auth.get('local_inference_authorized') is not True):
        raise ValueError('Explicit authorization of the fixed 256-answer extension is required')
    rows=validated_rows(root,schedule,config,spec)
    if len(rows)==536:return {'new_answers':0,'complete':True}
    if type(session_s) not in (float,int) or not math.isfinite(session_s) or session_s<=0:
        raise ValueError('Positive finite session allowance required')
    remaining=budget_summary(LEDGER)['scope_remaining_s']['calibration']
    request=min(session_s,remaining-120)
    if request<240:return {'status':'insufficient_calibration_allowance','remaining_s':remaining}
    with BudgetSession(LEDGER,'calibration',request,'Authorized fixed 256-answer m4 calibration increment') as budget:
        token=uuid.uuid4().hex
        env=dict(os.environ,FRAGILITY_M4_WORKER_TOKEN=token,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                 HF_HUB_DISABLE_TELEMETRY='1',PYTORCH_ENABLE_MPS_FALLBACK='0',PYTORCH_MPS_FAST_MATH='0')
        deadline=budget.start+budget.allowance-30
        command=[sys.executable,str(Path(__file__).resolve()),'_worker','--run',str(root),'--deadline',str(deadline),'--worker-token',token]
        result=bounded_child(command,deadline=deadline,cwd=REPO,env=env)
    return {**result,'budget':budget_summary(LEDGER)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','status','run','_worker'])
    parser.add_argument('--run',type=Path,default=DEFAULT_RUN)
    parser.add_argument('--authorize-local-inference',action='store_true')
    parser.add_argument('--package-sha256')
    parser.add_argument('--session-seconds',type=float,default=12600)
    parser.add_argument('--deadline',type=float,default=0,help=argparse.SUPPRESS)
    parser.add_argument('--worker-token',help=argparse.SUPPRESS)
    args=parser.parse_args();root=args.run.resolve()
    try:
        if args.action=='prepare':
            with BudgetSession(LEDGER,'calibration',120,'Prepare fixed m4 increment and verify inherited artifacts; no inference'):
                result=prepare(root)
        elif args.action=='status':result=status(root)
        elif args.action=='_worker':result=worker(root,args.deadline,args.worker_token)
        else:result=run(root,args.authorize_local_inference,args.package_sha256,args.session_seconds)
        print(json.dumps(result,indent=2,allow_nan=False))
    except (ValueError,RuntimeError,FileNotFoundError,BlockingIOError) as exc:
        parser.exit(2,f'error: {exc}\n')


if __name__=='__main__':main()
