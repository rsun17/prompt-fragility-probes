"""Optional serial recollection of the fixed study on MPS, into a fresh directory.

Default commands never load a model. Explicit --allow-model-calls is required.
This portable wrapper is new; historical two-worker execution sources are archived.
"""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from prompt_fragility import inference, stochastic_runner
from prompt_fragility.generate import make_manifest
from prompt_fragility.io import digest, read_json, read_jsonl
from prompt_fragility.signed_main import build_schedules, validate_config

KINDS=('main','stability','supplement_a')


def atomic(path,value):inference._atomic_json(path,value)


def prepare(repo,out):
    if out.exists():raise FileExistsError('Choose a new directory; existing runs remain unchanged')
    main=repo/'data/main';config=validate_config(read_json(main/'config.json'));excluded=read_json(main/'excluded_from_main.json')
    pool=make_manifest(config,exclude_structures=excluded['structure_ids'])
    if pool!=read_jsonl(main/'pool.jsonl'):raise ValueError('Generated fixed panel differs from the saved study')
    schedule,stability=build_schedules(pool,config,excluded['structure_ids'])
    if schedule!=read_jsonl(main/'schedule.jsonl') or stability!=read_jsonl(main/'stability_schedule.jsonl'):raise ValueError('Schedule mismatch')
    out.mkdir(parents=True)
    for kind in KINDS:
        target=out/kind;target.mkdir()
        source=repo/('data/supplement_a' if kind=='supplement_a' else 'data/main')
        shutil.copyfile(source/'config.json',target/'config.json')
        shutil.copyfile(source/('stability_schedule.jsonl' if kind=='stability' else 'schedule.jsonl'),target/'schedule.jsonl')
    atomic(out/'RUN.json',{'schema_version':1,'purpose':'Fresh serial reproduction of the published fixed study','model_calls':0,'schedule_hashes':{k:digest(read_jsonl(out/k/'schedule.jsonl')) for k in KINDS},'config_hashes':{k:digest(read_json(out/k/'config.json')) for k in KINDS}})
    atomic(out/'budget.json',{'planning_target_s':216000,'hard_cap_s':234000,'sessions':[]})
    return {'prepared':True,'model_calls':0,'responses':0,'root':str(out)}


def inputs(out,kind):
    if kind not in KINDS:raise ValueError('Unknown collection kind')
    marker=read_json(out/'RUN.json');root=out/kind;config=read_json(root/'config.json');schedule=read_jsonl(root/'schedule.jsonl')
    if digest(schedule)!=marker['schedule_hashes'][kind] or digest(config)!=marker['config_hashes'][kind]:raise ValueError('Fixed inputs changed')
    return root,config,schedule


@contextmanager
def verification_context():
    from .generation_checks import verify_main_direct
    original=stochastic_runner.verify_direct;stochastic_runner.verify_direct=verify_main_direct
    try:yield
    finally:stochastic_runner.verify_direct=original


class GuardedBackend:
    """Preserve the historical label-only and cache-guard behavior."""
    def __init__(self,engine):
        from prompt_fragility.mps_cache_guard import CacheGuard
        self.engine=engine;self.guard=CacheGuard(engine.torch)
    def __getattr__(self,name):return getattr(self.engine,name)
    @property
    def deadline(self):return self.engine.deadline
    @deadline.setter
    def deadline(self,v):self.engine.deadline=v
    def infer(self,*args,**kwargs):
        with self.guard.hooked(self.engine.model):result=self.engine.infer(*args,**kwargs)
        self.guard.release('after_answer');return result


def worker(out,kind,through,deadline,token):
    if not token or token!=os.environ.get('FRAGILITY_RECOLLECT_TOKEN'):raise ValueError('Budgeted parent process required')
    root,config,schedule=inputs(out,kind)
    if not 0<through<=len(schedule):raise ValueError('through exceeds this fixed panel')
    rows=stochastic_runner.load_rows(root,schedule,config,repair=True)
    if len(rows)>=through:return {'new_records':0,'saved_records':len(rows)}
    import torch
    from prompt_fragility.execution_v2.backend import LabelOnlyBackend
    torch.use_deterministic_algorithms(False)
    environment=inference._environment('hf','mps');env_file=root/'environment.json'
    if env_file.exists() and read_json(env_file)!=environment:raise ValueError('Resume environment changed')
    atomic(env_file,environment)
    engine=GuardedBackend(LabelOnlyBackend(config));engine.deadline=deadline
    fingerprint=root/'backend.json'
    if fingerprint.exists() and read_json(fingerprint)!=engine.fingerprint:raise ValueError('Model/tokenizer fingerprint changed')
    atomic(fingerprint,engine.fingerprint);engine.warmup()
    with verification_context():
        result=stochastic_runner.collect(config,schedule,root,'m4',engine,deadline=deadline,max_records=through-len(rows))
    atomic(root/('memory_'+uuid.uuid4().hex+'.json'),{'events':engine.guard.events,'checks':engine.guard.checks})
    return result


def launch(out,kind,through,session_seconds,allow):
    # Reject accidental model execution before imports or input mutation.
    if not allow:raise ValueError('Explicit --allow-model-calls is required; use replay for saved data')
    if not 210<=session_seconds<=3600:raise ValueError('Use a bounded session between 210 and 3600 seconds')
    root,config,schedule=inputs(out,kind)
    if not 0<through<=len(schedule):raise ValueError('Invalid fixed-panel endpoint')
    with (out/'collection.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ledger=read_json(out/'budget.json');used=sum(s['charged_s'] for s in ledger['sessions'])
        if used+session_seconds>ledger['hard_cap_s']:raise ValueError('Session would exceed the 65-hour ledger ceiling')
        started=time.monotonic();token=uuid.uuid4().hex
        session={'kind':kind,'through':through,'status':'reserved','charged_s':session_seconds,'reserved_s':session_seconds,'started_unix_s':time.time()}
        ledger['sessions'].append(session);atomic(out/'budget.json',ledger)
        env=dict(os.environ,FRAGILITY_RECOLLECT_TOKEN=token,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
        args=[sys.executable,'-m','prompt_fragility.repro.collect','_worker','--output',str(out),'--kind',kind,'--through',str(through),'--deadline',str(started+session_seconds-30),'--token',token]
        try:
            result=subprocess.run(args,env=env,timeout=session_seconds,check=False)
            if result.returncode:raise RuntimeError(f'Collector stopped with exit status {result.returncode}; saved responses retained')
        finally:
            session.update(status='finished',charged_s=time.monotonic()-started);atomic(out/'budget.json',ledger)
    return {'saved_records':len(stochastic_runner.load_rows(root,schedule,config)),'charged_hours':sum(s['charged_s'] for s in ledger['sessions'])/3600,'scope':'Fresh reproduction ledger; does not reset or amend historical study spending'}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=('prepare','run','status','_worker'));p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[3]);p.add_argument('--output',required=True,type=Path);p.add_argument('--kind',choices=KINDS,default='main');p.add_argument('--through',type=int,default=4);p.add_argument('--session-seconds',type=float,default=3600);p.add_argument('--allow-model-calls',action='store_true');p.add_argument('--deadline',type=float);p.add_argument('--token')
    a=p.parse_args();out=a.output.resolve()
    if a.command=='prepare':value=prepare(a.repo.resolve(),out)
    elif a.command=='run':value=launch(out,a.kind,a.through,a.session_seconds,a.allow_model_calls)
    elif a.command=='_worker':value=worker(out,a.kind,a.through,a.deadline,a.token)
    else:
        root,config,schedule=inputs(out,a.kind);value={'saved_records':len(stochastic_runner.load_rows(root,schedule,config)),'scheduled':len(schedule),'budget':read_json(out/'budget.json')}
    print(json.dumps(value,indent=2))

if __name__=='__main__':main()
