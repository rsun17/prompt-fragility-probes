"""Prepare, check, or explicitly launch the fixed Supplement A package locally."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
import uuid

import supplement_a_lib as lib
from prompt_fragility import inference as legacy
from prompt_fragility.io import digest, file_digest, read_json, write_json
from prompt_fragility.execution_v2.budget import BudgetSession, bounded_child, summary
from prompt_fragility.stochastic_runner import collect

# Reuse the tested durable-prefix publisher and MPS cache policy without editing them.
parallel=lib.module(lib.LEGACY/'parallel_main_memory_v2.py','supplement_parallel_storage')
atomic_json=parallel.atomic_json
adapter=SimpleNamespace(validated_rows=lib.validated_rows)


def authorization(root, package, approved, package_hash):
    path=Path(root)/'AUTHORIZATION.json'; a=read_json(path) if path.exists() else {}
    if (approved is not True or package_hash!=package['package_hash'] or a.get('package_hash')!=package_hash
            or a.get('supplement_inference_authorized') is not True or a.get('new_answers')!=lib.TOTAL
            or a.get('uploads_authorized') is not False or not a.get('approval_reference')):
        raise ValueError('User confirmation of this exact executable package is required before model calls')


def child_inputs(root, token):
    if not token or token!=os.environ.get('FRAGILITY_SUPPLEMENT_A_TOKEN'):
        raise ValueError('Authorized budget wrapper required before model loading')
    package,config,schedule=lib.inputs(root)
    authorization(root,package,True,package['package_hash'])
    active=[s for s in read_json(lib.LEDGER)['sessions'] if s['status']=='active']
    if len(active)!=1 or active[0].get('activity')!='supplement_a_collection':
        raise ValueError('An active supplement budget reservation is required')
    return package,config,schedule


@contextmanager
def collection_session(seconds, ledger=lib.LEDGER):
    if type(seconds) not in (int,float) or not math.isfinite(seconds) or not 240<=seconds<=3600:
        raise ValueError('A bounded 240-3600 second session is required')
    s=summary(ledger)
    if s['scope_remaining_s']['analysis']<3600:
        raise ValueError('Preserve one hour of analysis capacity before collection')
    allowance=min(seconds,s['remaining_to_hard_cap_s']-3600)
    scope=next((k for k in ('main','contingency','calibration','efficiency_validation','overrun')
                if s['scope_remaining_s'][k]>=240),None)
    if allowance<240 or scope is None:
        raise ValueError('Insufficient budget after reserving analysis')
    with BudgetSession(ledger,scope,allowance,'supplement-a-collection: two label workers') as session:
        session.row['activity']='supplement_a_collection';write_json(session.path,session.state)
        yield session


def prefix_receipt(root, name, count, package_hash):
    path=Path(root)/name; raw=(Path(root)/'responses.jsonl').read_bytes()
    if len(raw.splitlines())!=count:
        raise ValueError('Unexpected prefix record count')
    result={'passed':True,'package_hash':package_hash,'saved_answers':count,
            'prefix_bytes':len(raw),'prefix_sha256':hashlib.sha256(raw).hexdigest(),'pid':os.getpid()}
    if path.exists():
        verify_prefix(root,name,package_hash)
        return read_json(path)
    atomic_json(path,result);return result


def verify_prefix(root, name, package_hash):
    receipt=read_json(Path(root)/name)
    raw=(Path(root)/'responses.jsonl').read_bytes()
    if (receipt.get('passed') is not True or receipt['package_hash']!=package_hash
            or hashlib.sha256(raw[:receipt['prefix_bytes']]).hexdigest()!=receipt['prefix_sha256']):
        raise ValueError('Saved recovery prefix changed')
    return receipt


def check_first_four(root):
    root=Path(root); package,c,schedule=lib.inputs(root,history=True)
    rows=lib.validated_rows(root,schedule,c)
    if len(rows)!=4:
        raise ValueError('Exactly four scheduled answers required')
    verify_prefix(root,'first_two.json',package['package_hash'])
    sessions=read_json(root/'runtime.json')['sessions']
    first=[s for s in sessions if s.get('initial_records')==0 and s.get('saved_records')==2]
    resumed=[s for s in sessions if s.get('initial_records')==2 and s.get('saved_records')==4]
    if not first or not resumed or first[-1]['pid']==resumed[-1]['pid']:
        raise ValueError('Two separate saved/resumed collection processes required')
    if any(s['pid']==os.getpid() for s in sessions):
        raise ValueError('Use a fresh process for the recovery check')
    for session in (first[-1],resumed[-1]):
        folder=root/session['session_dir']
        if not session.get('clean_worker_exit') or session.get('failed'):
            raise ValueError('Successful worker cleanup required')
        for index in range(session['initial_records'],session['saved_records']):
            event=read_json(folder/f'memory_{index:04d}.json')
            if event.get('failed') or not event['events'] or any(not e['rng_unchanged'] or e['after']['driver_bytes']>12*1024**3 for e in event['events']):
                raise ValueError('First-four memory/RNG checks failed')
    result=prefix_receipt(root,'first_four_check.json',4,package['package_hash'])
    return {**result,'scheduled_answers_used':4,'additional_answers_for_check':0,
            'scope':'Saving, recovery, parser integrity and resource checks; answer accuracy is not a gate.'}


def model_worker(root, session_dir, index, deadline, token):
    _,config,schedule=child_inputs(root,token)
    # All model imports occur after authorization, package and budget checks.
    import torch
    from prompt_fragility.execution_v2.backend import LabelOnlyBackend
    guard_module=lib.module(lib.LEGACY/'mps_cache_guard.py','supplement_cache_guard')
    torch.use_deterministic_algorithms(False)
    reference=read_json(Path(root)/'reference_runtime.json')
    if legacy._environment('hf','mps')!=reference['environment']:
        raise ValueError('Validated runtime environment changed')
    started=time.monotonic();engine=LabelOnlyBackend(config);engine.deadline=deadline
    if engine.fingerprint!=reference['backend_fingerprint']:
        raise ValueError('Validated model/tokenizer fingerprint changed')
    engine.warmup();guard=guard_module.CacheGuard(torch);guard.release('warmup')
    session_dir=Path(session_dir)
    atomic_json(session_dir/f'ready_{index}.json',{'pid':os.getpid(),'loading_warmup_s':time.monotonic()-started})
    with guard.hooked(engine.model):
        for line in sys.stdin:
            position=json.loads(line)['schedule_index'];record=schedule[position]
            signal=session_dir/f'done_{position:04d}.json'
            guard.events=[];guard.checks=0
            try:
                outcome=collect(config,[record],parallel.pending_folder(root,record),'m4',engine,
                                deadline=deadline,max_records=1)
                row=parallel.read_pending(adapter,root,record,config)
                guard.release('after_answer')
                atomic_json(session_dir/f'memory_{position:04d}.json',{'schedule_index':position,
                    'worker':index,'events':guard.events,'generation_memory_checks':guard.checks})
                atomic_json(signal,{'status':'complete' if row else 'budget_interrupted',
                    'schedule_index':position,'record_id':record['record_id'],'worker':index,
                    'new_records':outcome['new_records']})
                if row is None:return
            except TimeoutError:
                atomic_json(signal,{'status':'budget_interrupted','schedule_index':position,'worker':index});return
            except BaseException as exc:
                atomic_json(session_dir/f'memory_{position:04d}.json',{'events':guard.events,'failed':True})
                atomic_json(signal,{'status':'failed','error':type(exc).__name__+': '+str(exc)})
                raise


def coordinator(root, through, deadline, token, session_dir):
    _,config,schedule=child_inputs(root,token)
    root=Path(root);session_dir=Path(session_dir)
    rows=lib.validated_rows(root,schedule,config,repair=True);initial=len(rows)
    ready=parallel.recover_pending(adapter,root,schedule,config,initial,through)
    parallel.publish_ready(adapter,root,schedule,config,rows,through,ready)
    if len(rows)==through:return {'saved_answers':len(rows),'new_published':len(rows)-initial}
    children=[];streams=[];busy={};next_index=len(rows);stop=False;started=time.monotonic()
    runtime=read_json(root/'runtime.json')
    entry={'pid':os.getpid(),'initial_records':initial,'through':through,'mode':'two_process_labels',
           'session_dir':str(session_dir.relative_to(root))}
    runtime['sessions'].append(entry);atomic_json(root/'runtime.json',runtime)
    try:
        for worker in (0,1):
            stream=(session_dir/f'worker_{worker}.log').open('x');streams.append(stream)
            child=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'model-worker',
                '--root',str(root),'--session-dir',str(session_dir),'--index',str(worker),
                '--deadline',str(deadline),'--token',token],cwd=lib.REPO,stdin=subprocess.PIPE,
                text=True,bufsize=1,stdout=stream,stderr=subprocess.STDOUT)
            children.append(child)
        while not all((session_dir/f'ready_{i}.json').exists() for i in (0,1)):
            if time.monotonic()+180>=deadline:raise TimeoutError('Model loading exhausted session allowance')
            if any(c.poll() is not None for c in children):raise RuntimeError('Worker failed before readiness')
            time.sleep(.05)
        entry['workers']=[read_json(session_dir/f'ready_{i}.json') for i in (0,1)]
        while len(rows)<through:
            for worker,position in list(busy.items()):
                done=session_dir/f'done_{position:04d}.json'
                if done.exists():
                    outcome=read_json(done)
                    if outcome['status']=='failed':raise RuntimeError(outcome['error'])
                    if outcome['status']=='budget_interrupted':stop=True
                    elif outcome['status']=='complete':ready.add(position)
                    else:raise ValueError('Unknown completion status')
                    del busy[worker]
                elif children[worker].poll() is not None:
                    raise RuntimeError('Worker exited without a completed task receipt')
            parallel.publish_ready(adapter,root,schedule,config,rows,through,ready)
            if time.monotonic()+180>=deadline or (root/'STOP_REQUESTED').exists():stop=True
            if not stop:
                while next_index<through:
                    if next_index in ready:next_index+=1;continue
                    assignment=parallel.next_dispatch(schedule,next_index,busy,through)
                    if assignment is None:break
                    worker,position=assignment
                    children[worker].stdin.write(json.dumps({'schedule_index':position})+'\n')
                    children[worker].stdin.flush();busy[worker]=position;next_index+=1
            if (stop or next_index>=through) and not busy:break
            time.sleep(.05)
        parallel.publish_ready(adapter,root,schedule,config,rows,through,ready)
        result={'saved_answers':len(rows),'new_published':len(rows)-initial,'through':through,
                'stopped_at_budget_margin':stop}
        atomic_json(session_dir/'RESULT.json',result);return result
    except BaseException:
        entry['failed']=True;raise
    finally:
        clean=True
        for child in children:
            if child.stdin and not child.stdin.closed:
                try:child.stdin.close()
                except BrokenPipeError:pass
        for child in children:
            try:child.wait(timeout=max(.1,min(5,deadline-time.monotonic())))
            except subprocess.TimeoutExpired:
                clean=False;child.terminate()
                try:child.wait(timeout=2)
                except subprocess.TimeoutExpired:child.kill();child.wait()
            if child.returncode!=0:clean=False
        for stream in streams:stream.close()
        entry.update(saved_records=len(rows),new_published=len(rows)-initial,
                     worker_wall_s=time.monotonic()-started,clean_worker_exit=clean)
        atomic_json(root/'runtime.json',runtime)


def run_session(root, through, approved, package_hash, seconds):
    root=Path(root);package,c,schedule=lib.inputs(root)
    authorization(root,package,approved,package_hash)
    if through not in (2,4,lib.TOTAL):
        raise ValueError('Only stages 2, 4 and 1152 are allowed')
    rows=lib.validated_rows(root,schedule,c,repair=True)
    if through==4:verify_prefix(root,'first_two.json',package_hash)
    if through==lib.TOTAL:verify_prefix(root,'first_four_check.json',package_hash)
    if len(rows)>=through:
        if len(rows)==2:prefix_receipt(root,'first_two.json',2,package_hash)
        return {'saved_answers':len(rows),'new_published':0,'stage_complete':True}
    if (root/'STOP_REQUESTED').exists():
        return {'status':'stop_requested','saved_answers':len(rows),'stage_complete':False}
    forecast=lib.forecast(root,len(rows))
    if not forecast['within_hard_cap']:
        return {'status':'resource_review_required','saved_answers':len(rows),'forecast':forecast,'stage_complete':False}
    with collection_session(seconds) as session:
        folder=root/'parallel_execution/sessions'/session.session_id;folder.mkdir(parents=True)
        session.row.update(initial_records=len(rows),session_dir=str(folder.relative_to(root)))
        write_json(session.path,session.state)
        deadline=session.start+session.allowance-30;token=uuid.uuid4().hex
        env=dict(os.environ,FRAGILITY_SUPPLEMENT_A_TOKEN=token,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
            HF_HUB_DISABLE_TELEMETRY='1',PYTHONDONTWRITEBYTECODE='1',PYTORCH_ENABLE_MPS_FALLBACK='0',PYTORCH_MPS_FAST_MATH='0')
        outcome=bounded_child([sys.executable,'-B',str(Path(__file__).resolve()),'coordinator','--root',str(root),
            '--through',str(through),'--deadline',str(deadline),'--token',token,'--session-dir',str(folder)],
            deadline=deadline,cwd=lib.REPO,env=env)
        after=lib.validated_rows(root,schedule,c,repair=True)
        session.row.update(saved_answers=len(after),newly_published_answers=len(after)-len(rows),worker_outcome=outcome)
        write_json(session.path,session.state)
    if outcome.get('returncode')!=0 and not outcome.get('watchdog_or_interrupt_stop'):
        raise RuntimeError('Collection worker failed; retain logs and investigate before resuming: '+str(outcome))
    if len(after)==2:prefix_receipt(root,'first_two.json',2,package_hash)
    result={'saved_answers':len(after),'new_published':len(after)-len(rows),
            'stage_complete':len(after)>=through,'worker':outcome,'budget':summary(lib.LEDGER)}
    if outcome.get('watchdog_or_interrupt_stop'):
        result['status']='watchdog_or_interrupt_stop'
    return result


def run(root, through, approved, package_hash, seconds=900, until_complete=False):
    root=Path(root)
    # Preflight the identity/authorization before creating a lock or reserving time.
    package,_,_=lib.inputs(root,history=True);authorization(root,package,approved,package_hash)
    with (root/'.execution.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            result=run_session(root,through,approved,package_hash,seconds)
            print(json.dumps(result,allow_nan=False),flush=True)
            if not until_complete or result.get('stage_complete') or result.get('status'):
                return result
            if result.get('new_published',0)==0:
                return {**result,'status':'no_progress_review_required'}


def status(root):
    package,c,schedule=lib.inputs(root)
    rows=lib.validated_rows(root,schedule,c)
    return {'package_hash':package['package_hash'],'saved_answers':len(rows),'scheduled_answers':lib.TOTAL,
        'complete':len(rows)==lib.TOTAL,'first_four_check_exists':(Path(root)/'first_four_check.json').exists(),
        'authorization_exists':(Path(root)/'AUTHORIZATION.json').exists(),'budget':summary(lib.LEDGER),
        'forecast':lib.forecast(root,len(rows)), 'scope':'Operational counts only; no hypothesis results.'}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','status','run','check-first-four','coordinator','model-worker'])
    p.add_argument('--root',type=Path,default=lib.RUN);p.add_argument('--through',type=int,default=lib.TOTAL)
    p.add_argument('--approved',action='store_true');p.add_argument('--package-hash')
    p.add_argument('--session-seconds',type=float,default=900);p.add_argument('--until-complete',action='store_true')
    p.add_argument('--session-dir',type=Path);p.add_argument('--deadline',type=float);p.add_argument('--token');p.add_argument('--index',type=int)
    args=p.parse_args()
    if args.action=='prepare':
        with BudgetSession(lib.LEDGER,'contingency',600,'supplement-a-preparation: freeze inputs and checked executable package'):
            result=lib.prepare(args.root)
    elif args.action=='status':result=status(args.root)
    elif args.action=='check-first-four':
        with BudgetSession(lib.LEDGER,'analysis',120,'supplement-a-preflight: first-four save and resume verification'):
            result=check_first_four(args.root)
    elif args.action=='run':result=run(args.root,args.through,args.approved,args.package_hash,args.session_seconds,args.until_complete)
    elif args.action=='coordinator':result=coordinator(args.root,args.through,args.deadline,args.token,args.session_dir)
    else:result=model_worker(args.root,args.session_dir,args.index,args.deadline,args.token)
    print(json.dumps(result,indent=2,allow_nan=False),flush=True)
