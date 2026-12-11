"""Bounded teacher-forced replay of saved tokens; no new sampled answers."""
from pathlib import Path
import gc
import importlib.util
import json
import os
import sys
import time

from prompt_fragility.io import read_json, read_jsonl, write_json, file_digest
from prompt_fragility.execution_v2.budget import BudgetSession, bounded_child, summary

REPO=Path(__file__).resolve().parents[2]
RUN=REPO/'runs/signed_main_120_2026-11-22'
OUT=RUN/'parallel_execution/memory_review_v1'
LEDGER=REPO/'private_validation/study_budget_v2.json'


def worker(deadline,token):
    if not token or token!=os.environ.get('FRAGILITY_MEMORY_DIAGNOSTIC_TOKEN'):
        raise ValueError('Budget wrapper required')
    spec=importlib.util.spec_from_file_location('memory_diagnostic_driver',REPO/'scripts/run_signed_main.py')
    d=importlib.util.module_from_spec(spec);spec.loader.exec_module(d)
    _,config,schedule=d.inputs(RUN);rows=d.validated_rows(RUN,schedule,config)
    # First long training measurement, chosen by order and token length only.
    row=next(r for r in rows if r['split']=='train' and r['role']=='measurement' and r['output_tokens']>=1000)
    from prompt_fragility.execution_v2.backend import LabelOnlyBackend
    import torch
    torch.use_deterministic_algorithms(False)
    engine=LabelOnlyBackend(config);engine.deadline=deadline
    reference=read_json(RUN/'reference_runtime.json')
    if engine.fingerprint!=reference['backend_fingerprint']:raise ValueError('Model identity changed')
    engine.warmup();snapshots=[]
    def snapshot(stage):
        torch.mps.synchronize()
        value={'stage':stage,'current_tensor_bytes':torch.mps.current_allocated_memory(),
               'driver_bytes':torch.mps.driver_allocated_memory(),'monotonic_s':time.monotonic()}
        snapshots.append(value);print(json.dumps(value),flush=True)
        write_json(OUT/'memory_replay_progress.json',{'record_id':row['record_id'],'snapshots':snapshots,'new_sampled_answers':0})
    def release(stage):
        before=torch.mps.get_rng_state().clone();cpu=torch.get_rng_state().clone()
        snapshot(stage+'_before');gc.collect();torch.mps.empty_cache();snapshot(stage+'_after')
        if not torch.equal(before,torch.mps.get_rng_state()) or not torch.equal(cpu,torch.get_rng_state()):
            raise ValueError('Cache release changed RNG state')
    release('warmup')
    inputs=engine._inputs(row['prompt']);ids=row['generated_token_ids'];n=inputs['input_ids'].shape[1]
    start=time.monotonic()
    with torch.inference_mode():
        result=engine.model(**inputs,use_cache=True,logits_to_keep=1,return_dict=True)
        for index,token_id in enumerate(ids[:-1]):
            if time.monotonic()+15>=deadline:raise TimeoutError('Replay deadline reached')
            result=engine.model(input_ids=torch.tensor([[token_id]],device=engine.device),
                attention_mask=torch.ones((1,n+index+1),dtype=torch.long,device=engine.device),
                past_key_values=result.past_key_values,use_cache=True,logits_to_keep=1,return_dict=True)
            if (index+1)%128==0:
                snapshot('saved_token_'+str(index+1))
                if torch.mps.driver_allocated_memory()>16*1024**3:release('bounded_mid_replay_'+str(index+1))
        del result
    release('after_replay')
    report={'record_id':row['record_id'],'saved_tokens':len(ids),'new_sampled_answers':0,
            'model_settings_changed':False,'snapshots':snapshots,'replay_s':time.monotonic()-start,
            'scope':'Teacher-forced saved-token path tests memory release only; it is not a new scientific response or a speed benchmark.'}
    write_json(OUT/'MEMORY_REPLAY.json',report)


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='worker':worker(float(sys.argv[2]),sys.argv[3])
    else:
        if not (RUN/'STOP_REQUESTED').exists():raise ValueError('Main collectors must be stopped')
        assert summary(LEDGER)['active_reservations']==0
        prefix=file_digest(RUN/'responses.jsonl')
        with BudgetSession(LEDGER,'contingency',600,'parallel memory diagnosis: saved-token replay, no new sampled answers') as session:
            token=session.session_id;deadline=session.start+session.allowance-30
            env=dict(os.environ,FRAGILITY_MEMORY_DIAGNOSTIC_TOKEN=token,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                     HF_HUB_DISABLE_TELEMETRY='1',PYTHONDONTWRITEBYTECODE='1',PYTORCH_ENABLE_MPS_FALLBACK='0',PYTORCH_MPS_FAST_MATH='0')
            outcome=bounded_child([sys.executable,'-B',str(Path(__file__)),'worker',str(deadline),token],deadline=deadline,cwd=REPO,env=env)
            if file_digest(RUN/'responses.jsonl')!=prefix:raise ValueError('Main answers changed')
        write_json(OUT/'MEMORY_REPLAY_COMPLETION.json',{'worker':outcome,'main_responses_unchanged':True,'main_prefix_sha256':prefix,'budget':summary(LEDGER)})
