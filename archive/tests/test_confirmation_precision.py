"""Hypothetical planning must obey the same charged audit boundary as real replay."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path('scripts').resolve()))
from plan_confirmation_precision import ranked_hits, evaluate_scenario
from prompt_fragility.audit import replay,FAMILIES


def test_group_cost_shortcut_matches_query_by_query_replay():
    rng=np.random.default_rng(21)
    for attempt in range(20):
        n=8; scores=rng.normal(size=n)
        full=[];stop=[];event=[];features=[];sources=[];panels=[]
        for i in range(n):
            sid=str(i); costs=rng.uniform(.1,3,size=12)
            fail=int(rng.integers(0,16))
            feature=float(rng.uniform(0,.1))
            sources.append({'source_id':sid,'correct':True,'elapsed_s':1.,'feature_costs':{'answer_s':feature}})
            for j,cost in enumerate(costs):
                panels.append({'source_id':sid,'family':FAMILIES[j%3],'panel_order':j,
                               'correct':j!=fail,'elapsed_s':float(cost)})
            full.append(costs.sum());stop.append(costs[:fail+1].sum() if fail<12 else costs.sum())
            event.append(fail<12);features.append(feature)
        actual=replay(sources,panels,{str(i):float(scores[i]) for i in range(n)},policy='ranked',
                      feature_kind='answer',prediction_s=.001*n,budget_fraction=.2)['discoveries']
        assert int(ranked_hits(scores,full,stop,event,features)[0])==actual


def test_boundary_failure_and_feature_cost_are_charged():
    # Two groups, 20% of 100 seconds = 20 seconds. First failure at 20 counts.
    assert ranked_hits([2.,1.],[50.,50.],[20.,1.],[1.,1.],[0.,0.],scoring_per_group=0)[0]==1
    assert ranked_hits([2.,1.],[50.,50.],[20.,1.],[1.,1.],[.01,0.],scoring_per_group=0)[0]==0


def test_small_planning_run_is_reproducible_and_not_a_model_result():
    data=np.array([[12.,12.,12.,12.],[2.,12.,5.,12.],[1.,0.,1.,0.],[.02,.02,.02,.02]])
    a=evaluate_scenario(data,20,1.,77,datasets=3,bootstraps=10)
    b=evaluate_scenario(data,20,1.,77,datasets=3,bootstraps=10)
    assert a==b and len(a['intervals'])==3
