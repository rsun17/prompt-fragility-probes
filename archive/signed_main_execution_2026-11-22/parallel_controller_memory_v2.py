"""Bounded parallel main collection, then the unchanged frozen analysis pipeline."""
from __future__ import annotations
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import traceback

from prompt_fragility.io import read_json, file_digest
from prompt_fragility.execution_v2.budget import BudgetSession, summary

HERE=Path(__file__).resolve().parent


def module(name):
    spec=importlib.util.spec_from_file_location('parallel_controller_'+name,HERE/(name+'.py'))
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


def forecast(schedule,count,reference,status,sessions):
    """Runtime-only estimate; neither answers nor correctness are arguments."""
    remaining=schedule[count:];times=reference['serial_seconds_by_kind']
    point=sum(times['feature'] if r['role']!='measurement' else times[r['family']]/1.2 for r in remaining)
    # Retain the conservative pilot panel floor. Apply the same conservative
    # speed factor only to its measurement share; features remain serial.
    feature_fraction=sum(r['role']!='measurement' for r in remaining)/max(1,len(remaining))
    floor=reference['serial_panel_seconds_per_answer']*len(remaining)*(feature_fraction+(1-feature_fraction)/1.2)
    point=max(point,floor)
    recent=[s for s in sessions if s.get('activity')=='main_collection_parallel_memory_v2'
            and s['status']=='finished' and s.get('newly_published_answers',0)>=20][-3:]
    if recent:
        # Use whole-machine elapsed time, including loading and serialization,
        # not a sum of the two overlapping workers' answer times.
        wall_rate=sum(s['charged_s'] for s in recent)/sum(s['newly_published_answers'] for s in recent)
        point=max(point,wall_rate*len(remaining))
    reserve=status['scope_remaining_s']['analysis']+status['scope_remaining_s']['stability']
    projected=status['charged_s']+1.25*point+reserve+120
    return {'remaining_answers':len(remaining),'remaining_collection_point_s':point,
            'reserved_analysis_stability_s':reserve,'projected_total_with_headroom_s':projected,
            'within_hard_cap':projected<=status['hard_cap_s'],'within_plan':projected<=status['planning_target_s'],
            'scope':'Runtime-only planning. 1.2x conservative label speedup, serial features, 25% headroom; no outcome selection.'}


def launch(base,parallel,first_four=False):
    folder=base.RUN/'parallel_execution';folder.mkdir(exist_ok=True)
    index=len(list(folder.glob('collection_*.log')))+1;log=folder/f'collection_{index:03d}.log'
    base.update('parallel_preflight_collecting' if first_four else 'parallel_main_collecting',
                session_log=str(log.relative_to(base.RUN)),budget=summary(base.LEDGER))
    cmd=[base.PYTHON,'-B',str(HERE/'parallel_main_memory_v2.py'),'run','--root',str(base.RUN),
         '--session-seconds','600' if first_four else '900']
    if first_four:cmd.append('--first-four')
    with log.open('x') as stream:
        done=subprocess.run(cmd,cwd=base.REPO,env=base.environment(),stdout=stream,stderr=subprocess.STDOUT)
    if done.returncode:raise RuntimeError('Parallel collection failed; preserve '+str(log))


def main():
    base=module('controller');parallel=module('parallel_main_memory_v2')
    if (base.RUN/'FINAL_INTEGRITY.json').exists():return
    checks=read_json(parallel.PREP/'PROGRAM_CHECKS.json')
    if not checks['passed'] or checks['controller_sha256']!=file_digest(Path(__file__)):
        raise ValueError('Controller differs from checked implementation')
    d,_,config,schedule,auth=parallel.checked_inputs(base.RUN)
    if auth.get('controller_sha256')!=file_digest(Path(__file__)):
        raise ValueError('Controller differs from authorized implementation')
    reference=read_json(base.RUN/'parallel_execution/timing_reference.json')
    if file_digest(base.RUN/'parallel_execution/timing_reference.json')!=auth['timing_reference_sha256']:
        raise ValueError('Pre-switch runtime reference changed')
    # Short process lifetimes also bound framework/CPU caches that the public
    # MPS allocator cache-release API does not promise to reclaim.
    for _ in range(200):
        base.require_not_stopped()
        rows=d.validated_rows(base.RUN,schedule,config)
        preflight=base.RUN/'parallel_execution/preflight_memory_v2.json'
        if not preflight.exists():
            if len(rows)<auth['activation_saved_answers']+4:
                launch(base,parallel,True)
                continue
            # This fresh process performs no model generation.
            with BudgetSession(base.LEDGER,'contingency',120,'parallel main: fresh-process save and recovery check'):
                subprocess.run([base.PYTHON,'-B',str(HERE/'parallel_main_memory_v2.py'),'check-preflight','--root',str(base.RUN)],
                               cwd=base.REPO,env=base.environment(),check=True)
            base.update('parallel_preflight_passed',saved_answers=len(rows),budget=summary(base.LEDGER))
        if len(rows)==3960:
            base.update('parallel_main_collection_complete',saved_answers=len(rows),budget=summary(base.LEDGER))
            # Original frozen train/validation fitting, 40 serial stability
            # responses, test evaluation, and reporting are reused unchanged.
            return base.main()
        prediction=forecast(schedule,len(rows),reference,summary(base.LEDGER),read_json(base.LEDGER)['sessions'])
        if not prediction['within_hard_cap']:
            base.update('stopped_for_resource_review',saved_answers=len(rows),forecast=prediction);return
        base.update('parallel_main_ready',saved_answers=len(rows),forecast=prediction)
        launch(base,parallel)
        after=d.validated_rows(base.RUN,schedule,config)
        if len(after)<=len(rows):raise RuntimeError('Parallel session made no published progress')
    raise RuntimeError('Finite session safety limit reached')


if __name__=='__main__':
    try:main()
    except BaseException as exc:
        base=module('controller')
        base.update('stopped_for_review',error=type(exc).__name__+': '+str(exc),budget=summary(base.LEDGER))
        traceback.print_exc();sys.exit(1)
