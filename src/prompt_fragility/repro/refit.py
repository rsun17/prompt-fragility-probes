"""Rebuild the published lightweight predictors from saved features, on CPU only."""
from __future__ import annotations
import argparse
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
import sys
import time
import numpy as np
from threadpoolctl import threadpool_limits
from prompt_fragility.answer_readout import parse_normalized
from prompt_fragility.io import read_json, read_jsonl
from prompt_fragility.learning import _Features, _fit, OBSERVABLES
from prompt_fragility.signed_main import learner_features
from prompt_fragility.stochastic_design import estimate_targets, FAMILIES
from prompt_fragility.stochastic_learning import fit_signed, fit_h2, permute_training_targets
from . import main_methods as mm, diagnostic_methods as dm
from .replay import NoModelImports, equivalent, write, verify_manifest


def main_fits(data):
    root=data/'main';config=read_json(root/'config.json');raw=read_jsonl(root/'responses.jsonl');schedule=read_jsonl(root/'schedule.jsonl');pool=read_jsonl(root/'pool.jsonl')
    # Filter first: no test measurement target enters any fit/selection call.
    targets={s:estimate_targets([r for r in schedule if r['split']==s],[r for r in raw if r['split']==s],4) for s in ('train','validation')}
    features=mm.feature_view(learner_features(pool,raw))
    bundles={'H1':mm.attach_cache(fit_signed(config,features,targets['train'],targets['validation'],root))}
    bundles.update({'H2_'+f:mm.attach_cache(b) for f,b in fit_h2(config,features,targets['train'],targets['validation'],root).items()})
    protocol=read_json(root/'analysis/analysis_protocol.json')
    permuted=permute_training_targets(targets['train'],protocol['negative_control']['seed'])
    bundles['negative_control']=mm.attach_cache(fit_signed(config,features,permuted,targets['validation'],root))
    predictions={name:mm.frozen_predictions(bundle) for name,bundle in bundles.items()}
    selection={name:bundle['selection'] for name,bundle in bundles.items()}
    expected=read_json(root/'analysis/predictions.json');equivalent(predictions,expected,'refit main predictions',atol=1e-10)
    old_selection=read_json(root/'analysis/selection.json')
    for name,item in selection.items():
        for key in ('selected_baseline','baseline_spec','correction_spec'):
            equivalent(item[key],old_selection[name][key],f'{name} selection {key}')
        test_rows=[deepcopy(bundles[name]['rows'][sid]) for sid in predictions[name]['source_ids']]
        for row in test_rows: row.update(gold='POISONED',correct=True,readouts={'future':-999},future_outcome=-999)
        for method in ('baseline','augmented'):
            equivalent(bundles[name][method](test_rows).tolist(),predictions[name][method],name+' future-label invariance',atol=1e-12)
    # Evaluate saved independent input responses using the same fixed fitted predictor.
    extra=learner_features(pool,read_jsonl(root/'stability/responses.jsonl'))
    for row in extra:row['feature_path']='stability/'+row['feature_path']
    bundle=mm.add_stability_inputs(bundles['H1'],extra,root,config['model']['layers'])
    reference=read_json(data/'three_response/results.json');ids=reference['source_ids'];by_source=defaultdict(list)
    for row in bundle['stability_rows']:by_source[row['base_source_id']].append(row)
    rounds=[[bundle['rows'][sid] for sid in ids]]+[[sorted(by_source[sid],key=lambda r:r['record_id'])[j] for sid in ids] for j in (0,1)]
    scores={name:np.stack([bundle[name](rr) for rr in rounds]).tolist() for name in ('baseline','augmented')}
    equivalent(scores,reference['predictions'],'refit stability predictions',atol=1e-10)
    return {'predictions':predictions,'selection':selection,'three_response_predictions':scores}


def diagnostic_fits(data,deadline):
    root=data/'main';raw=read_jsonl(root/'responses.jsonl');pool=read_jsonl(root/'pool.jsonl')
    rows=[]
    for r in learner_features(pool,raw):
        item={k:deepcopy(r[k]) for k in ('source_id','structure_id','record_id','split','role','family','feature_path','feature_sha256','response')}
        item['observables']={k:r['observables'].get(k) for k in OBSERVABLES}
        item['readable']=parse_normalized(r['response'],truncated=r['truncated'])['answer'] is not None
        rows.append(item)
    rows.sort(key=lambda r:r['source_id']);features=_Features(rows,root,list(dm.LAYERS))
    splits={s:[r for r in rows if r['split']==s] for s in ('train','validation','test')};targets={}
    for split in ('train','validation'):
        dev=[r for r in raw if r['split']==split];ids=[r['source_id'] for r in splits[split]]
        feature={r['source_id']:r for r in dev if r['role']=='feature'}
        dec=dm.decomposition([r for r in dev if r['role']=='measurement'],ids,dm.POLICIES[0],8)
        targets[split]={'current_correctness':np.asarray([feature[s]['readouts'][dm.POLICIES[0]]['correct'] for s in ids],dtype=float),**{k:dec[k].mean(axis=1) for k in dm.TASKS[1:]}}
    models={};selections={};classes={}
    for task in dm.TASKS:
        models[task],selections[task]=dm.fit_one(task,splits['train'],splits['validation'],targets['train'][task],targets['validation'][task],features,deadline)
        classes[task]={};binary=task==dm.TASKS[0];y=targets['train'][task];vy=targets['validation'][task]
        for kind in ('mean','z_ridge','z_trees','answer_text_ridge'):
            winner=min((v for v in selections[task]['baseline_candidates'] if v['spec']['kind']==kind),key=lambda x:x['validation_mse'])
            fitted=_fit(winner['spec'],splits['train'],y,splits['train'],features,3,[],task)
            equivalent(float(np.mean((dm.adjusted(fitted(splits['validation']),splits['validation'],binary)-vy)**2)),winner['validation_mse'],'class validation',atol=1e-10)
            classes[task][kind]={**winner,'predictions':dm.adjusted(fitted(splits['test']),splits['test'],binary).tolist()}
        if binary:
            rate=float(y[np.asarray([r['readable'] for r in splits['train']])].mean())
            classes[task]['readable_training_prior']={'spec':{'kind':'readable_training_prior','rate':rate},'validation_mse':float(np.mean((dm.adjusted(np.full(len(vy),rate),splits['validation'],True)-vy)**2)),'predictions':dm.adjusted(np.full(len(splits['test']),rate),splits['test'],True).tolist()}
    pred={'source_ids':[r['source_id'] for r in splits['test']],'tasks':{task:{name:method(splits['test']).tolist() for name,method in bundle.items()} for task,bundle in models.items()}}
    equivalent(pred,read_json(data/'offline_diagnostics/predictions.json'),'refit diagnostics',atol=1e-10)
    equivalent(selections,read_json(data/'offline_diagnostics/selection.json'),'refit diagnostic selection',atol=1e-10)
    equivalent(classes,read_json(data/'offline_diagnostics/baseline_class_predictions.json'),'refit baseline classes',atol=1e-10)
    return {'predictions':pred,'selection':selections,'baseline_class_predictions':classes}


def run(repo,out,max_seconds=1800):
    if out.exists():raise FileExistsError('Choose a fresh output directory')
    sys.meta_path.insert(0,NoModelImports());verify_manifest(repo);start=time.monotonic()
    with threadpool_limits(limits=1):
        main=main_fits(repo/'data');diagnostics=diagnostic_fits(repo/'data',start+max_seconds)
    if {'torch','transformers','huggingface_hub'} & set(sys.modules):raise ValueError('Unexpected model import')
    out.mkdir(parents=True);write(out/'main_refit.json',main);write(out/'diagnostic_refit.json',diagnostics)
    report={'passed':True,'model_calls':0,'saved_data_only':True,'main_and_H2_selections_match':True,'all_frozen_predictions_match_atol':1e-10,'test_outcomes_used_for_fitting':False,'elapsed_s':time.monotonic()-start,'input_files_verified_after':verify_manifest(repo)}
    write(out/'VERIFICATION.json',report);return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[3]);p.add_argument('--output',required=True,type=Path);p.add_argument('--max-seconds',type=float,default=1800)
    a=p.parse_args();print(json.dumps(run(a.repo.resolve(),a.output.resolve(),a.max_seconds),indent=2))

if __name__=='__main__':main()
