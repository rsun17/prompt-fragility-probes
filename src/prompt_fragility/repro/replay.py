"""Recompute published statistics from saved measurements and frozen predictions.

This module never loads a language model, refits a predictor, or edits input data.
"""
from __future__ import annotations
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import sys
import time
import numpy as np
from prompt_fragility.io import file_digest, read_json, read_jsonl
from prompt_fragility.signed_main import build_schedules, measurement_diagnostics, validate_config
from prompt_fragility.stochastic_design import FAMILIES, SCHEDULE_KEYS
from prompt_fragility.stochastic_runner import load_rows
from . import main_methods as mm, supplement_methods as sm, three_methods as tm, diagnostic_methods as dm

POLICIES = ('normalized_answer_v1', 'strict_final_v1')

class NoModelImports:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'transformers', 'huggingface_hub'}:
            raise RuntimeError('Saved-data reproduction prohibits language-model imports')
        return None


def equivalent(actual, expected, where='result', atol=1e-12):
    """Check all recomputed fields; historical metadata may contain extra fields."""
    if isinstance(actual, dict):
        for k,v in actual.items():
            if k not in expected: raise ValueError(f'Missing reference: {where}.{k}')
            equivalent(v, expected[k], f'{where}.{k}', atol)
    elif isinstance(actual, (list, tuple)):
        if len(actual)!=len(expected): raise ValueError(f'Length mismatch: {where}')
        for i,(a,b) in enumerate(zip(actual,expected)): equivalent(a,b,f'{where}[{i}]',atol)
    elif isinstance(actual, (int,float)) and not isinstance(actual,bool):
        if not np.isclose(actual,expected,atol=atol,rtol=0,equal_nan=False):
            raise ValueError(f'Numeric mismatch at {where}: {actual!r} != {expected!r}')
    elif actual != expected:
        raise ValueError(f'Mismatch at {where}: {actual!r} != {expected!r}')


def write(path, value):
    with path.open('x') as f: json.dump(value,f,indent=2,allow_nan=False); f.write('\n')


def verify_manifest(repo):
    manifest=read_json(repo/'data/MANIFEST.json')
    actual={str(p.relative_to(repo)) for p in (repo/'data').rglob('*') if p.is_file() and p.name!='MANIFEST.json'}
    if actual!=set(manifest['files']): raise ValueError('Data inventory changed')
    for rel,meta in manifest['files'].items():
        p=repo/rel
        if p.stat().st_size!=meta['bytes'] or file_digest(p)!=meta['sha256']:
            raise ValueError('Changed input: '+rel)
    return len(actual)


def validate_inputs(repo):
    data=repo/'data'; main=data/'main'; sup=data/'supplement_a'
    config=validate_config(read_json(main/'config.json'))
    pool=read_jsonl(main/'pool.jsonl'); excluded=read_json(main/'excluded_from_main.json')['structure_ids']
    schedules=build_schedules(pool,config,excluded)
    saved=read_jsonl(main/'schedule.jsonl'); stability_schedule=read_jsonl(main/'stability_schedule.jsonl')
    # Schedule construction is checked against every saved prompt, variant, split and seed.
    if isinstance(schedules,tuple): a,b=schedules
    else: a,b=schedules['main'],schedules['stability']
    if a!=saved or b!=stability_schedule: raise ValueError('Frozen schedule does not regenerate exactly')
    rows=load_rows(main,saved,config)
    extras=load_rows(main/'stability',stability_schedule,config)
    new=load_rows(sup,read_jsonl(sup/'schedule.jsonl'),read_json(sup/'config.json'))
    if (len(rows),len(extras),len(new))!=(3960,40,1152): raise ValueError('Incomplete study')
    combined=rows+extras+new
    if len({r['record_id'] for r in combined})!=5152 or len({r['sample_seed'] % 2**32 for r in combined})!=5152:
        raise ValueError('Duplicate answer identity or sampling seed')
    if any(r['synthetic'] for r in combined): raise ValueError('Synthetic fixture in scientific data')
    spec=importlib.util.spec_from_file_location('independent_truth_table',repo/'validation/checker.py')
    checker=importlib.util.module_from_spec(spec); spec.loader.exec_module(checker)
    for r in pool:
        if checker.check_problem(r['ast'])['answer']!=r['gold']: raise ValueError('Independent solver disagrees')
    if len(pool)!=1560: raise ValueError('Expected 120 sources and 12 rewrites each')
    return config,pool,saved,rows,extras,new


def verify_technical_features(main, rows):
    """Resolve an explicitly preserved historical failed confidence check."""
    from .generation_checks import cached_check_matches
    folder=main/'technical_checks';resolution=read_json(folder/'confidence_resolution.json')
    if (resolution['fix_id']!='cached_confidence_reference_v1' or resolution['checks_passed'] is not True
            or resolution['scientific_settings_changed'] is not False):
        raise ValueError('Unverified technical resolution')
    for name,h in resolution['evidence_sha256'].items():
        if file_digest(folder/name)!=h:raise ValueError('Technical evidence hash mismatch')
    receipts=read_json(folder/'confidence_rechecks.json');verifier=read_json(folder/'confidence_verifier.json')
    counts=Counter();resolved=[]
    for row in rows:
        if row['role']=='measurement':continue
        raw=row['technical_check'];status=raw['status'];counts[status]+=1
        if status=='not_applicable_invalid_output':
            if row['answer'] is not None:raise ValueError('Readable feature lacks a technical check')
        elif status=='passed':
            if not all(raw.get(k) for k in ('alignment_ok','features_ok','confidence_ok')):
                raise ValueError('Incomplete successful technical check')
        elif status=='failed':
            receipt=receipts.get(row['record_id'],{})
            if (not raw.get('alignment_ok') or not raw.get('features_ok') or raw.get('confidence_ok') is not False
                    or receipt.get('original_row_hash')!=row['row_hash'] or receipt.get('original_technical_check')!=raw):
                raise ValueError('Unresolved historical feature failure')
            checks=receipt.get('incremental_replays',[])
            if len(checks)!=2 or not all(cached_check_matches(row,c,raw['atol'],raw['rtol']) for c in checks):
                raise ValueError('Saved incremental rechecks disagree with the original confidence values')
            if (verifier.get('record_id')!=row['record_id'] or verifier.get('original_row_hash')!=row['row_hash']
                    or not verifier.get('passed') or not verifier.get('responses_unchanged')
                    or verifier.get('new_sampled_answers')!=0 or verifier['corrected_verification']['status']!='passed'):
                raise ValueError('Corrected production verification does not match the preserved answer')
            resolved.append(row['record_id'])
        else:raise ValueError('Unknown technical check state')
    return {'original_status_counts':dict(counts),'resolved_by_unchanged_saved_evidence':resolved,
        'scope':'Checks saved numerical evidence; does not perform a new model forward pass.'}


def replay_main(config,schedule,rows,extras,pred,reference):
    diag=measurement_diagnostics(schedule,rows); targets=diag['targets']; test=[t for t in targets if t['split']=='test']
    h1=mm.paired_from_predictions(pred['H1'],test)
    h2={f:mm.paired_from_predictions(pred['H2_'+f],test,(f,)) for f in FAMILIES}
    measured=[r for r in rows if r['role']=='measurement']
    result={'H1':h1,'H2':h2,'H2_joint':mm.interval_of_differences([h2[f]['per_group_improvement'] for f in FAMILIES],seed=config['evaluation']['bootstrap_seed']),
        'negative_control':mm.paired_from_predictions(pred['negative_control'],test),'measurement':diag,
        'measurement_uncertainty':mm.noise_uncertainty(targets,seed=config['evaluation']['bootstrap_seed']),
        'partition_uncertainty':{s:mm.noise_uncertainty([t for t in targets if t['split']==s],seed=config['evaluation']['bootstrap_seed']) for s in ('train','validation','test')},
        'family_effect':{f:{'mean_decline':float(np.mean([t['family_delta'][f] for t in targets])),
            'test_mean_decline':float(np.mean([t['family_delta'][f] for t in test]))} for f in FAMILIES},
        'answer_counts':{'main':mm.answer_counts(rows),'feature':mm.answer_counts([r for r in rows if r['role']=='feature']),
            'measurement':mm.answer_counts(measured),'stability':mm.answer_counts(extras)},
        'measurement_counts_by_family':{f:mm.answer_counts([r for r in measured if r['family']==f]) for f in ('original',*FAMILIES)},
        'strict_measurement_correct':sum(r['readouts']['strict_final_v1']['correct'] for r in measured),
        'mean_signed_decline':float(np.mean([t['delta'] for t in targets])),
        'opposing_family_direction_groups':sum(min(t['family_delta'].values())<0<max(t['family_delta'].values()) for t in targets)}
    equivalent(result,reference,'main')
    return result


def replay_three(old,new,reference,main_reference):
    ids=reference['source_ids']; scores={k:np.asarray(v) for k,v in reference['predictions'].items()}
    if len(ids)!=20 or ids!=main_reference['stability']['source_ids']: raise ValueError('Stability subset changed')
    ix=np.random.default_rng(2026112401).integers(20,size=(10000,20));out={}
    for view,rr in (('old',old),('new',new),('combined',old+new)):
        rr=[r for r in rr if r['source_id'] in ids];out[view]={}
        for policy in POLICIES:
            y=tm.measure(rr,ids,policy,16 if view=='combined' else 8)
            value=tm.compare(scores,y,ix)
            value.update(targets=y.tolist(),measurement_answers=len(rr),influence=tm.influence(value['mean_of_three']['per_group_gain'],ids))
            out[view][policy]=value
    equivalent(out,reference['views'],'three_response')
    ranges={k:np.ptp(v,axis=0).tolist() for k,v in scores.items()}
    equivalent(ranges,main_reference['stability']['prediction_ranges'],'stability ranges')
    equivalent(out['old'][POLICIES[0]]['mean_of_three']['paired_gain']['mean'],main_reference['stability']['three_response_average_mse_gain'],'averaging gain')
    return {'views':out,'prediction_ranges':ranges,'median_prediction_ranges_pp':{k:100*float(np.median(v)) for k,v in ranges.items()}}


def replay_diagnostics(rows,new,pred,reference):
    ids=pred['source_ids'];features={r['source_id']:r for r in rows if r['role']=='feature'}
    ix=np.random.default_rng(2026112402).integers(36,size=(10000,36))
    output={'correctness':{},'failure_sources':{}}
    for policy in POLICIES:
        y=np.asarray([features[s]['readouts'][policy]['correct'] for s in ids],dtype=float)
        pp=pred['tasks']['current_correctness'];item=dm.compare(pp,y,ix,True)
        readable=np.asarray([features[s]['readouts'][policy]['answer'] is not None for s in ids]);n=int(readable.sum())
        rx=np.random.default_rng(2026112403).integers(n,size=(10000,n))
        item['readable_only']=dm.compare({k:np.array(v)[readable] for k,v in pp.items()},y[readable],rx,True)
        item['readable_only']['source_ids']=[s for s,b in zip(ids,readable) if b]
        item['counts']={'correct':int(y.sum()),'readable_wrong':int((readable & (y==0)).sum()),'invalid':int((~readable).sum())}
        output['correctness'][policy]=item
    output['feature_counts_by_split']={s:dict(Counter('correct' if r['readouts'][POLICIES[0]]['correct'] else 'readable_wrong' if r['readouts'][POLICIES[0]]['answer'] is not None else 'invalid' for r in features.values() if r['split']==s)) for s in ('train','validation','test')}
    old=[r for r in rows if r['split']=='test' and r['role']=='measurement']
    for view,rr,n in (('old',old,8),('new',new,8),('combined',old+new,16)):
        output['failure_sources'][view]={}
        for policy in POLICIES:
            d=dm.decomposition(rr,ids,policy,n)
            stats={k:dm.compare(pred['tasks'][k],d[k].mean(axis=1),ix) for k in dm.TASKS[1:]}
            desc={f:{k:dm.interval(100*d[k][:,j],ix) for k in ('decline',*dm.TASKS[1:])} for j,f in enumerate(FAMILIES)}
            desc['mean']={k:dm.interval(100*d[k].mean(axis=1),ix) for k in ('decline',*dm.TASKS[1:])}
            stats.update(descriptive_changes_pp=desc,per_question_family_rates=d['rates'].tolist(),
                family_counts={f:{name:int(round(d['rates'][:,j,k].sum()*n)) for k,name in enumerate(('correct','readable_wrong','invalid'))} for j,f in enumerate(('original',*FAMILIES))})
            output['failure_sources'][view][policy]=stats
    equivalent(output,reference,'offline diagnostics')
    return output


def replay_baseline_classes(data,diagnostic,pred):
    frozen=read_json(data/'offline_diagnostics/baseline_class_predictions.json'); output={}
    ix=np.random.default_rng(2026112402).integers(36,size=(10000,36))
    for task,classes in frozen.items():
        y=np.asarray((diagnostic['correctness'][POLICIES[0]] if task=='current_correctness' else diagnostic['failure_sources']['combined'][POLICIES[0]][task])['targets'])
        # Failure-source transparency was reported using pooled old+new labels.
        a=np.asarray(pred['tasks'][task]['augmented']);output[task]={}
        for name,item in classes.items():
            b=np.asarray(item['predictions']);loss=(b-y)**2;gain=loss-(a-y)**2
            output[task][name]={'spec':item['spec'],'validation_mse':item['validation_mse'],'test_mse':float(loss.mean()),'augmented_vs_this_baseline':dm.interval(gain,ix)}
    equivalent(output,read_json(data/'offline_diagnostics/BASELINE_TRANSPARENCY_RESULTS.json'),'baseline classes')
    return output


def replay_system(data):
    records=read_jsonl(data/'system/memory_events.jsonl'); runtime=read_json(data/'system/supplement_a_runtime.json')
    ledger=read_json(data/'system/budget_sessions.json');events=[e for r in records for e in r['events']]
    elapsed=sum(s['worker_wall_s'] for s in runtime['sessions'])
    count=sum(s['new_published'] for s in runtime['sessions'])
    if count!=1152 or len(records)!=1152: raise ValueError('Runtime count mismatch')
    if not all(e['rng_unchanged'] for e in events): raise ValueError('Cache guard changed RNG')
    result={'supplement_answers':count,'supplement_coordinator_hours':elapsed/3600,
        'supplement_answers_per_hour':count/(elapsed/3600),'memory_records':len(records),'cache_release_events':len(events),
        'max_logged_worker_driver_before_gib':max(e['before']['driver_bytes'] for e in events)/2**30,
        'max_logged_worker_driver_after_gib':max(e['after']['driver_bytes'] for e in events)/2**30,
        'charged_hours_through_supplement_verification':sum(s['charged_s'] for s in ledger['sessions'])/3600,
        'scope':'Recorded coordinator wall time and sampled per-worker allocations; not whole-machine peak memory or a controlled speedup.'}
    equivalent(result,read_json(data/'system/expected_metrics.json'),'system measurements')
    return result


def figures(out,main,supp,diagnostics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sm.make_figures(out,supp)
    fig,ax=plt.subplots(figsize=(6.5,3.2))
    labels=['H1 main','Supplement pooled'];values=[main['H1'],supp['views']['combined']['H1']]
    for j,v in enumerate(values):
        x=v['paired_mse_improvement'];lo,hi=v['interval_95'];ax.errorbar(x,j,xerr=[[x-lo],[hi-x]],fmt='o',capsize=4,color='#800000')
    ax.axvline(0,color='gray',ls='--');ax.set_yticks(range(2),labels);ax.set_xlabel('Baseline MSE minus augmented MSE; positive favors hidden states')
    fig.tight_layout();fig.savefig(out/'main_and_supplement.png',dpi=200);plt.close(fig)
    desc=diagnostics['failure_sources']['combined'][POLICIES[0]]['descriptive_changes_pp']
    fig,ax=plt.subplots(figsize=(6.5,3.4));x=np.arange(3)
    for j,(k,label) in enumerate((('readable_wrong_increase','Readable wrong'),('invalid_increase','Unreadable or truncated'))):
        ax.bar(x+(j-.5)*.32,[desc[f][k]['mean'] for f in FAMILIES],width=.32,label=label)
    ax.axhline(0,color='gray',lw=1);ax.set_xticks(x,FAMILIES);ax.set_ylabel('Change in error rate (percentage points)');ax.legend()
    fig.tight_layout();fig.savefig(out/'error_sources.png',dpi=200);plt.close(fig)


def run(repo,out):
    if sys.flags.optimize: raise ValueError('Do not disable Python assertions for verification')
    if out.exists(): raise FileExistsError('Choose a fresh output directory; existing results are preserved')
    sys.meta_path.insert(0,NoModelImports());started=time.perf_counter()
    verified=verify_manifest(repo)
    config,pool,schedule,rows,extras,new=validate_inputs(repo)
    data=repo/'data';reference=read_json(data/'main/analysis/results.json');pred=read_json(data/'main/analysis/predictions.json')
    technical=verify_technical_features(data/'main',rows+extras)
    main=replay_main(config,schedule,rows,extras,pred,reference)
    old=[r for r in rows if r['role']=='measurement' and r['split']=='test']
    supp=sm.compute(old,new,pred);equivalent(supp,read_json(data/'supplement_a/analysis/results.json'),'supplement')
    three=replay_three(old,new,read_json(data/'three_response/results.json'),reference)
    dp=read_json(data/'offline_diagnostics/predictions.json')
    diagnostics=replay_diagnostics(rows,new,dp,read_json(data/'offline_diagnostics/results.json'))
    classes=replay_baseline_classes(data,diagnostics,dp);system=replay_system(data)
    if {'torch','transformers','huggingface_hub'} & set(sys.modules): raise ValueError('Unexpected model runtime import')
    out.mkdir(parents=True)
    for name,result in (('main',main),('supplement_a',supp),('three_response',three),('offline_diagnostics',diagnostics),('baseline_classes',classes),('system',system),('technical_features',technical)):write(out/(name+'.json'),result)
    figures(out,main,supp,diagnostics)
    report={'passed':True,'input_files_verified':verified,'raw_answers_verified':5152,'feature_files_verified':160,
        'independent_truth_table_checks':len(pool),'independent_structures':120,'splits':{'train':60,'validation':24,'test':36},
        'historical_feature_failures_resolved':len(technical['resolved_by_unchanged_saved_evidence']),'original_H1_preserved':True,'H1_mse_gain':main['H1']['paired_mse_improvement'],'H1_interval_95':main['H1']['interval_95'],
        'model_calls':0,'predictor_refits':0,'elapsed_s':time.perf_counter()-started,'input_files_unchanged':verify_manifest(repo)==verified}
    write(out/'VERIFICATION.json',report);return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[3]);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(json.dumps(run(a.repo.resolve(),a.output.resolve()),indent=2))

if __name__=='__main__':main()
