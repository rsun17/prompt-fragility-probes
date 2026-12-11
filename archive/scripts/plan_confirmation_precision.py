"""Prespecified hypothetical precision planning, never a fitted-probe result."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np

from prompt_fragility.audit import common_call_cost, panel_index
from prompt_fragility.io import read_json, write_json
from run_confirmation_pilot import inputs


def ranked_hits(score, full_cost, stop_cost, failure, feature_cost, scoring_per_group=.001):
    """Vectorized equivalent of first-failure serial replay for fixed group ranks."""
    score,full_cost,stop_cost,failure,feature_cost=[np.atleast_2d(x) for x in (score,full_cost,stop_cost,failure,feature_cost)]
    if len({x.shape for x in (score,full_cost,stop_cost,failure,feature_cost)})!=1:
        raise ValueError('Every planning array must have the same shape')
    budget=.2*full_cost.sum(axis=1)-feature_cost.sum(axis=1)-scoring_per_group*score.shape[1]
    order=np.argsort(-score,axis=1,kind='stable')
    cumulative=np.take_along_axis(stop_cost,order,axis=1).cumsum(axis=1)
    events=np.take_along_axis(failure,order,axis=1)
    return ((cumulative<=budget[:,None])*events).sum(axis=1)


def prototypes(root):
    _,_,_,rows=inputs(root)
    sources=[r for r in rows if r['family']=='original' and r['correct']]
    groups=panel_index(sources,[r for r in rows if r['family']!='original'])
    data=[]
    for s in sources:
        g=groups[s['source_id']]
        costs=np.array([common_call_cost(r) for r in g])
        failures=np.array([not r['correct'] for r in g])
        end=int(np.flatnonzero(failures)[0])+1 if failures.any() else 12
        data.append((costs.sum(),costs[:end].sum(),float(failures.any()),s['feature_costs']['answer_s']))
    if not data: raise ValueError('At least one complete eligible group is required')
    return np.array(data,dtype=float).T


def draw(data,n,count,rng):
    idx=rng.integers(data.shape[1],size=(count,n))
    full,stop,y,features=(x[idx] for x in data)
    z0,z1=rng.normal(size=(2,count,n))
    return full,stop,y,features,z0,z1


def score_gain(sample,alpha,feature_multiplier=1.):
    full,stop,y,features,z0,z1=sample
    base=.5*y+z0
    extended=(.5+alpha)*y+.8*z0+.6*z1
    b=ranked_hits(base,full,stop,y,np.zeros_like(features))
    h=ranked_hits(extended,full,stop,y,features*feature_multiplier)
    return (h-b)*100/y.shape[1]


def evaluate_scenario(data,n,alpha,seed,feature_multiplier=1.,datasets=100,bootstraps=1000):
    rng=np.random.default_rng(seed)
    intervals=[]
    for _ in range(datasets):
        sample=draw(data,n,1,rng)
        full,stop,y,features,z0,z1=[x[0] for x in sample]
        base=.5*y+z0
        extended=(.5+alpha)*y+.8*z0+.6*z1
        index=rng.integers(n,size=(bootstraps,n))
        b=ranked_hits(base[index],full[index],stop[index],y[index],np.zeros_like(features[index]))
        h=ranked_hits(extended[index],full[index],stop[index],y[index],features[index]*feature_multiplier)
        difference=(h-b)*100/n
        low,high=np.quantile(difference,[.025,.975])
        intervals.append({'gain_per_100':float(score_gain(sample,alpha,feature_multiplier)[0]),
                          'low':float(low),'high':float(high),'width':float(high-low)})
    return {'alpha':float(alpha),'feature_multiplier':feature_multiplier,'datasets':datasets,'bootstrap_repetitions':bootstraps,
        'mean_gain_per_100':float(np.mean([x['gain_per_100'] for x in intervals])),
        'median_interval_width_per_100':float(np.median([x['width'] for x in intervals])),
        'minimum_interval_width_per_100':min(x['width'] for x in intervals),
        'maximum_interval_width_per_100':max(x['width'] for x in intervals),'intervals':intervals}


def run(root):
    summary=read_json(root/'summary.json')
    if not all(summary['primary_gates'].values()):
        raise ValueError('A failed basic gate cannot be rescued by precision planning')
    data=prototypes(root)
    start=time.perf_counter(); candidates=[]
    for N in (400,600,800):
        n=N//5
        rng=np.random.default_rng(20261120+N)
        calibration=draw(data,n,64,rng)
        grid=np.arange(0.,8.001,.25)
        gains=np.array([score_gain(calibration,alpha).mean() for alpha in grid])
        selected={target:int(np.argmin(abs(gains-target))) for target in (5,10)}
        scenarios={'no_additional_signal':evaluate_scenario(data,n,0.,20261120+N*100+1)}
        for target,index in selected.items():
            scenarios[f'target_{target}']=evaluate_scenario(data,n,float(grid[index]),20261120+N*100+target)
            scenarios[f'target_{target}'].update(calibration_target_per_100=target,
                calibrated_gain_per_100=float(gains[index]),target_supported=bool(abs(gains[index]-target)<=1.))
        scenarios['target_5_double_feature_cost']=evaluate_scenario(data,n,float(grid[selected[5]]),20261120+N*100+5,feature_multiplier=2.)
        target=scenarios['target_5']
        item={'N':N,'test_groups':n,'precision_pass':target['target_supported'] and target['median_interval_width_per_100']<=10,
              'scenarios':scenarios,'calibration':{'alpha_grid':grid.tolist(),'mean_gains_per_100':gains.tolist(),'datasets':64}}
        candidates.append(item)
        write_json(root/'precision_partial.json',{'candidates':candidates,'elapsed_s':time.perf_counter()-start})
        print({'N':N,'target_supported':target['target_supported'],'median_width':target['median_interval_width_per_100'],'precision_pass':item['precision_pass']},flush=True)
    result={'kind':'hypothetical_planning_only','seed':20261120,'candidates':candidates,'elapsed_s':time.perf_counter()-start,
        'source':'Predeclared CONFIRMATION_PLAN_2026-11-20.md; fixed complete confirmation groups',
        'not_a_trained_predictor_result':True,'scoring_cost_per_group_s':.001,
        'limitations':'Invented score relationships and resampling a small empirical pool. Conditional precision, not guaranteed power or measured hidden-state gains.'}
    write_json(root/'precision_assessment.json',result)
    return {'status':'planning_complete','elapsed_s':result['elapsed_s']}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True,type=Path)
    print(run(p.parse_args().run))
