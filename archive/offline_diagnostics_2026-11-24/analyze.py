"""Bounded, post-results diagnostics from existing local responses only."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / 'src'), str(REPO / 'scripts')]

class NoInferenceImports:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'transformers', 'huggingface_hub'}:
            raise RuntimeError('Language-model runtime imports are prohibited')
        return None

sys.meta_path.insert(0, NoInferenceImports())
import numpy as np
from joblib.externals import cloudpickle
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from prompt_fragility.answer_readout import parse_normalized
from prompt_fragility.inference import dual_readouts
from prompt_fragility.io import digest, file_digest, read_json, read_jsonl
from prompt_fragility.learning import _Features, _fit, _folds, _preprocess, OBSERVABLES
from prompt_fragility.signed_main import learner_features
from prompt_fragility.execution_v2.budget import BudgetSession, summary
import supplement_a_lib as lib

MAIN, SUP = lib.MAIN, lib.RUN
PRIOR = REPO / 'runs/three_response_review_2026-11-24'
OUT = REPO / 'runs/offline_diagnostics_2026-11-24'
TASKS = ('current_correctness', 'readable_wrong_increase', 'invalid_increase')
FAMILIES = ('original', 'reorder', 'rename', 'template')
POLICIES = ('normalized_answer_v1', 'strict_final_v1')
ALPHAS = (0.1, 1, 10, 100, 1000)
LAYERS = (9, 18, 27, 36)
SEED = 2026112402

def write(path, obj):
    with path.open('x') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write('\n')

def close(a, b):
    np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)

def raw_data():
    return read_jsonl(MAIN/'responses.jsonl'), read_jsonl(SUP/'responses.jsonl')

def inputs():
    raw = read_jsonl(MAIN/'responses.jsonl')
    enriched = learner_features(read_jsonl(MAIN/'pool.jsonl'), raw)
    rows = []
    for r in enriched:
        assert r['role'] == 'feature'
        allowed = ('source_id','structure_id','record_id','split','role','family',
                   'feature_path','feature_sha256','response')
        item = {k:deepcopy(r[k]) for k in allowed}
        item['observables'] = {k:r['observables'].get(k) for k in OBSERVABLES}
        item['readable'] = parse_normalized(r['response'], truncated=r['truncated'])['answer'] is not None
        rows.append(item)
    rows.sort(key=lambda r:r['source_id'])
    assert len(rows) == len({r['source_id'] for r in rows}) == len({r['structure_id'] for r in rows}) == 120
    assert Counter(r['split'] for r in rows) == {'train':60,'validation':24,'test':36}
    forbidden = {'gold','correct','readouts','error_type','measurement'}
    assert all(not forbidden.intersection(r) for r in rows)
    return rows

def state(r, policy):
    v = r['readouts'][policy]
    c = int(v['correct'])
    w = int(v['answer'] is not None and not v['correct'])
    u = int(v['answer'] is None)
    assert c + w + u == 1
    assert not r.get('truncated', False) or u == 1
    return np.array([c,w,u], dtype=float)

def decomposition(rows, ids, policy, per_family):
    """Unconditional category rates; retain every assigned measurement."""
    grouped = {sid:{f:[] for f in FAMILIES} for sid in ids}
    assert len({r['record_id'] for r in rows}) == len(rows)
    for r in rows:
        assert r['role'] == 'measurement' and r['source_id'] in grouped
        grouped[r['source_id']][r['family']].append(state(r,policy))
    rates = np.empty((len(ids),4,3))
    for i,sid in enumerate(ids):
        for j,f in enumerate(FAMILIES):
            assert len(grouped[sid][f]) == per_family
            rates[i,j] = np.mean(grouped[sid][f],axis=0)
    close(rates.sum(axis=2), 1)
    # Positive delta means reduced accuracy / increased error after rewriting.
    decline = rates[:,0,0,None] - rates[:,1:,0]
    wrong = rates[:,1:,1] - rates[:,0,1,None]
    invalid = rates[:,1:,2] - rates[:,0,2,None]
    close(decline, wrong + invalid)
    return {'rates':rates, 'decline':decline, 'readable_wrong_increase':wrong,
            'invalid_increase':invalid}

def development_targets(rows):
    """Test responses are filtered before any outcome is accessed here."""
    dev = [r for r in rows if r['split'] in ('train','validation')]
    raw = [r for r in read_jsonl(MAIN/'responses.jsonl') if r['split'] in ('train','validation')]
    features = {r['source_id']:r for r in raw if r['role']=='feature'}
    out = {}
    for split in ('train','validation'):
        ids = [r['source_id'] for r in dev if r['split']==split]
        d = decomposition([r for r in raw if r['split']==split and r['role']=='measurement'],ids,POLICIES[0],8)
        out[split] = {'source_ids':ids,
            'current_correctness':np.array([features[sid]['readouts'][POLICIES[0]]['correct'] for sid in ids],dtype=float),
            **{k:d[k].mean(axis=1) for k in TASKS[1:]}}
    return out

def adjusted(pred, rows, binary):
    pred = np.asarray(pred, dtype=float)
    if binary:
        pred = np.clip(pred,0,1) * np.array([r['readable'] for r in rows])
    return pred

def fit_one(task, train, valid, y, vy, features, deadline):
    assert all(r['split']=='train' for r in train)
    assert all(r['split']=='validation' for r in valid)
    assert set(r['structure_id'] for r in train).isdisjoint(r['structure_id'] for r in valid)
    assert y.shape==(len(train),) and vy.shape==(len(valid),)
    binary = task == TASKS[0]
    assert not binary or set(y).issubset({0.,1.})
    def guard():
        if time.monotonic() > deadline:
            raise TimeoutError('Offline diagnostic runtime bound reached; no automatic expansion')
    def base(spec, rr, yy):
        fit = _fit(spec,rr,yy,rr,features,3,[],task)
        return lambda new:adjusted(fit(new),new,binary)
    grid = [{'kind':'mean'}]
    grid += [{'kind':'z_ridge','alpha':a} for a in ALPHAS]
    grid += [{'kind':'z_trees','alpha':a,'max_depth':d} for d in (1,2,3,4) for a in ALPHAS]
    grid += [{'kind':'answer_text_ridge','alpha':a,'max_features':n} for n in (128,512,2048,4096) for a in ALPHAS]
    candidates = []; selected = None
    for spec in grid:
        guard()
        model = base(spec,train,y)
        loss = float(np.mean((model(valid)-vy)**2))
        candidates.append({'spec':spec,'validation_mse':loss})
        if selected is None or loss < selected[0]: selected = (loss,spec,model)
    _, spec, baseline = selected
    oof = np.empty(len(train)); trace=[]
    for ti,hi in _folds(train,3):
        tr,he = [train[i] for i in ti],[train[i] for i in hi]
        assert set(r['structure_id'] for r in tr).isdisjoint(r['structure_id'] for r in he)
        oof[hi] = base(spec,tr,y[ti])(he)
        trace.append({'train':[r['source_id'] for r in tr],'held':[r['source_id'] for r in he]})
    residual = y-oof
    choices = {}; models = {'baseline':baseline}
    for method in ('hidden_only','augmented'):
        best = None; records=[]
        target = y if method=='hidden_only' else residual
        for layer in LAYERS:
            prep = _preprocess()
            matrix = prep.fit_transform(features.hidden(train,'answer',layer))
            for alpha in ALPHAS:
                guard()
                ridge = Ridge(alpha=alpha,solver='lsqr',tol=1e-6).fit(matrix,target)
                def predict(new, m=ridge, p=prep, l=layer, add=(method=='augmented')):
                    z = m.predict(p.transform(features.hidden(new,'answer',l)))
                    if add: z = z + baseline(new)
                    return adjusted(z,new,binary)
                loss = float(np.mean((predict(valid)-vy)**2))
                entry={'spec':{'layer':layer,'alpha':alpha},'validation_mse':loss}
                records.append(entry)
                if best is None or loss < best[0]: best=(loss,entry['spec'],predict)
        choices[method]={'selected':best[1],'validation_mse':best[0],'candidates':records}
        models[method]=best[2]
    selection={'baseline_spec':spec,'baseline_validation_mse':selected[0],
        'baseline_candidates':candidates, 'hidden_models':choices, 'folds':trace,
        'training_ids':[r['source_id'] for r in train], 'validation_ids':[r['source_id'] for r in valid],
        'criterion':'validation Brier loss' if binary else 'validation MSE',
        'binary_probability_clip_and_shared_readability_gate':binary,
        'hidden_model_type':'ridge; hidden-only and grouped-OOF residual correction',
        'test_targets_accepted_by_fit':False}
    return models,selection

def interval(x, ix):
    x=np.asarray(x,dtype=float)
    return {'mean':float(x.mean()),'interval_95':np.quantile(x[ix].mean(axis=1),[.025,.975]).tolist()}

def compare(pred, y, ix, binary=False):
    pred={k:np.asarray(v,dtype=float) for k,v in pred.items()}
    losses={k:(v-y)**2 for k,v in pred.items()}
    out={'targets':y.tolist(),'n':len(y),'models':{},'comparisons':{}}
    for k,v in pred.items():
        assert v.shape==y.shape and np.isfinite(v).all()
        stats={'mse':float(losses[k].mean()),'rmse_pp':100*float(np.sqrt(losses[k].mean()))}
        if binary:
            stats.update(brier=stats['mse'],accuracy_at_half=float(np.mean((v>=.5)==y)),
                auroc=float(roc_auc_score(y,v)) if len(set(y))==2 else None)
        out['models'][k]=stats
    for method in ('hidden_only','augmented'):
        gain=losses['baseline']-losses[method]
        inf=interval(gain,ix)
        loo=(gain.sum()-gain)/(len(y)-1)
        out['comparisons'][method] = {**inf,'per_group_gain':gain.tolist(),
            'groups_favoring_method':int((gain>0).sum()),'groups_favoring_baseline':int((gain<0).sum()),
            'leave_one_out_gain_range':[float(loo.min()),float(loo.max())],
            'leave_one_out_positive':int((loo>0).sum())}
    return out

def check():
    # The decomposition must include invalid responses and use equal family weights.
    rr=[]; rid=0
    for sid in ('one','two'):
        for f in FAMILIES:
            outcomes = ([(True,'YES'),(False,'NO')] if f=='original' else
                        [(False,'NO'),(False,None)] if f=='template' else [(True,'YES'),(True,'YES')])
            for c,a in outcomes:
                rr.append({'record_id':str(rid),'source_id':sid,'role':'measurement','family':f,
                           'readouts':{POLICIES[0]:{'correct':c,'answer':a}}});rid+=1
    d=decomposition(rr,['one','two'],POLICIES[0],2)
    close(d['decline'],[[-.5,-.5,.5]]*2)
    close(d['decline'],d[TASKS[1]]+d[TASKS[2]])
    try: decomposition(rr[:-1],['one','two'],POLICIES[0],2)
    except AssertionError: pass
    else: raise AssertionError('Incomplete panels must fail')
    close(adjusted([-.3,.7,1.4],[{'readable':True},{'readable':False},{'readable':True}],True),[0,0,1])
    # Predictor inputs have no gold answers; readability does not use correctness.
    assert parse_normalized('Answer: NO',truncated=False)['answer']=='NO'
    assert parse_normalized('Answer: YES',truncated=True)['answer'] is None
    # Paired comparisons and bootstrap must preserve pairing.
    y=np.array([0.,1.,0.]); p={'baseline':[0,1,0],'hidden_only':[1,0,1],'augmented':[.5,.5,.5]}
    ix=np.array([[0,1,2],[0,0,0],[1,1,1]])
    got=compare(p,y,ix,True)
    close(got['comparisons']['augmented']['mean'],-.25)
    close(got['comparisons']['hidden_only']['mean'],-1)
    write(OUT/'PROGRAM_CHECKS.json',{'passed':True,'checks':['partition identity','signed decomposition identity',
        'incomplete panel rejection','shared validity gate and probability clipping','gold-free parsing','paired loss and resampling arithmetic'],
        'language_model_calls':0})

def prepare():
    assert not OUT.exists(), 'Never overwrite an earlier diagnostic run'
    OUT.mkdir()
    plan={'author':'Ruihan Sun','status':'Post-results exploratory analysis; not a new confirmatory H1',
        'original_H1':'Preserved without refitting or rewriting its results',
        'tasks':list(TASKS),'splits':{'train':60,'validation':24,'test':36},
        'feature_scope':'One saved original feature response per structure; no stability responses in training or evaluation',
        'correctness':'Operational correctness under frozen normalized scoring; every structure retained',
        'correctness_fairness':'All methods set probability to zero for visibly invalid current responses. Readable-only evaluation is a prespecified descriptive sensitivity, not a new fitted target.',
        'failure_targets':'Mean over three families of increases in unconditional readable-wrong and invalid rates. Their sum equals signed accuracy decline. Truncation belongs to invalid.',
        'fitting':'New diagnostic predictors only. Fit on train; choose by validation MSE; freeze before diagnostic test evaluation. Historical test results already known.',
        'baseline_grid':{'kinds':['mean','z_ridge','z_trees','answer_text_ridge'],'alphas':list(ALPHAS),
                         'tree_depths':[1,2,3,4],'text_max_features':[128,512,2048,4096]},
        'hidden_grid':{'layers':list(LAYERS),'alphas':list(ALPHAS),'models':['hidden-only ridge','3-fold grouped OOF residual ridge correction']},
        'correctness_loss':'Brier score; clipped ridge predictions, shared visible-readability gate; AUROC and threshold accuracy descriptive',
        'primary_decomposition_view':'Combined old + Supplement A test measurements under normalized parsing',
        'sensitivities':['old and new measurements separately','strict parser with unchanged normalized-trained predictors'],
        'resampling':'10000 shared paired group bootstrap samples, fixed fitted models; exploratory intervals, no selection or multiplicity adjustment',
        'bootstrap_seed':SEED,'influence':'All leave-one-group-out gains, without exclusions',
        'decision':'Consider fresh-question verification only for a coherent augmented-vs-strong-baseline signal, robust to simple influence and scoring checks. No outcome-dependent retuning in this round. A positive hidden-only association is insufficient.',
        'limits':'Small training and test samples. This diagnoses these measured representations and learners, not absence or presence of all internal knowledge. No causal error attribution.',
        'language_model_calls':0,'new_answers':0,'uploads':0,'new_experiment_authorized':False,
        'script_sha256':file_digest(Path(__file__))}
    write(OUT/'PLAN.json',plan)
    protected={str(p.relative_to(REPO)):file_digest(p) for root in (MAIN,SUP,PRIOR) for p in root.rglob('*') if p.is_file()}
    write(OUT/'protected_before.json',protected)
    check()

def fit(deadline):
    assert file_digest(Path(__file__))==read_json(OUT/'PLAN.json')['script_sha256']
    assert read_json(OUT/'PROGRAM_CHECKS.json')['passed']
    rows=inputs(); targets=development_targets(rows)
    features=_Features(rows,MAIN,list(LAYERS))
    for r in rows: assert features.hashes[r['source_id']]==r['feature_sha256']
    train=[r for r in rows if r['split']=='train']; valid=[r for r in rows if r['split']=='validation']
    test=[r for r in rows if r['split']=='test']
    assert [r['source_id'] for r in train]==targets['train']['source_ids']
    assert [r['source_id'] for r in valid]==targets['validation']['source_ids']
    bundles={}; selections={}; predictions={}
    for task in TASKS:
        models,selection=fit_one(task,train,valid,targets['train'][task],targets['validation'][task],features,deadline)
        bundles[task]=models; selections[task]=selection
        predictions[task]={k:m(test).tolist() for k,m in models.items()}
        print(json.dumps({'task_frozen':task,'baseline':selection['baseline_spec'],
            'correction':selection['hidden_models']['augmented']['selected']}),flush=True)
    with (OUT/'diagnostic_models.pkl').open('xb') as f: cloudpickle.dump(bundles,f)
    write(OUT/'selection.json',selections)
    write(OUT/'predictions.json',{'source_ids':[r['source_id'] for r in test],'tasks':predictions})
    write(OUT/'FIT_RECEIPT.json',{'selection_frozen':True,'test_outcomes_passed_to_fit':False,
        'historical_test_results_already_observed':True,'diagnostic_fit_only':True,
        'files':{p:file_digest(OUT/p) for p in ('diagnostic_models.pkl','selection.json','predictions.json')},
        'training_target_sha256':digest({s:{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in d.items()} for s,d in targets.items()})})

def evaluate():
    receipt=read_json(OUT/'FIT_RECEIPT.json')
    for p,h in receipt['files'].items(): assert file_digest(OUT/p)==h
    rows=inputs(); old,new=raw_data()
    assert len(old)==3960 and len(new)==1152
    assert len({r['record_id'] for r in old+new})==5112
    assert len({r['sample_seed'] % 2**32 for r in old+new})==5112
    for r in old+new:
        assert r['row_hash']==digest({k:v for k,v in r.items() if k!='row_hash'})
        assert r['readouts']==dual_readouts(r['response'],r['truncated'],r['gold'])
        assert r['synthetic'] is False
    raw_features={r['source_id']:r for r in old if r['role']=='feature'}
    predictions=read_json(OUT/'predictions.json');ids=predictions['source_ids']
    assert len(ids)==36 and ids==[r['source_id'] for r in rows if r['split']=='test']
    ix=np.random.default_rng(SEED).integers(36,size=(10000,36))
    output={'author':'Ruihan Sun','scope':'Post-results exploratory diagnostics; original H1 unchanged',
        'source_ids':ids,'bootstrap_seed':SEED,'correctness':{},'failure_sources':{},
        'predictions_sha256':file_digest(OUT/'predictions.json'),'language_model_calls':0,'new_answers':0,'uploads':0}
    for policy in POLICIES:
        y=np.array([raw_features[sid]['readouts'][policy]['correct'] for sid in ids],dtype=float)
        pred=predictions['tasks'][TASKS[0]]
        item=compare(pred,y,ix,True)
        readable=np.array([raw_features[sid]['readouts'][policy]['answer'] is not None for sid in ids])
        n=int(readable.sum());rx=np.random.default_rng(SEED+1).integers(n,size=(10000,n))
        item['readable_only']=compare({k:np.array(v)[readable] for k,v in pred.items()},y[readable],rx,True)
        item['readable_only']['source_ids']=[sid for sid,b in zip(ids,readable) if b]
        item['counts']={'correct':int(y.sum()),'readable_wrong':int((readable & (y==0)).sum()),'invalid':int((~readable).sum())}
        output['correctness'][policy]=item
    output['feature_counts_by_split']={s:dict(Counter(
        'correct' if r['readouts'][POLICIES[0]]['correct'] else 'readable_wrong' if r['readouts'][POLICIES[0]]['answer'] is not None else 'invalid'
        for r in raw_features.values() if r['split']==s)) for s in ('train','validation','test')}
    old_test=[r for r in old if r['split']=='test' and r['role']=='measurement']
    for view,rr,n in (('old',old_test,8),('new',new,8),('combined',old_test+new,16)):
        output['failure_sources'][view]={}
        for policy in POLICIES:
            d=decomposition(rr,ids,policy,n)
            stats={k:compare(predictions['tasks'][k],d[k].mean(axis=1),ix) for k in TASKS[1:]}
            desc={}
            for j,f in enumerate(FAMILIES[1:]):
                desc[f]={k:interval(100*d[k][:,j],ix) for k in ('decline',*TASKS[1:])}
            desc['mean']={k:interval(100*d[k].mean(axis=1),ix) for k in ('decline',*TASKS[1:])}
            stats['descriptive_changes_pp']=desc
            stats['family_counts']={f:{name:int(round(d['rates'][:,j,k].sum()*n)) for k,name in enumerate(('correct','readable_wrong','invalid'))} for j,f in enumerate(FAMILIES)}
            stats['per_question_family_rates']=d['rates'].tolist()
            output['failure_sources'][view][policy]=stats
    for policy in POLICIES:
        for task in TASKS[1:]:
            views={v:output['failure_sources'][v][policy][task] for v in ('old','new','combined')}
            close(views['combined']['targets'],(np.array(views['old']['targets'])+views['new']['targets'])/2)
            for method in ('hidden_only','augmented'):
                close(views['combined']['comparisons'][method]['per_group_gain'],
                      (np.array(views['old']['comparisons'][method]['per_group_gain'])+views['new']['comparisons'][method]['per_group_gain'])/2)
    write(OUT/'results.json',output)
    protected=read_json(OUT/'protected_before.json')
    for p,h in protected.items(): assert file_digest(REPO/p)==h
    assert not {'torch','transformers','huggingface_hub'}.intersection(sys.modules)
    write(OUT/'INTEGRITY.json',{'passed':True,'protected_files_unchanged':len(protected),
        'record_hashes_and_readouts_verified':5112,'feature_files_verified':120,
        'split_counts':{'train':60,'validation':24,'test':36},'decomposition_and_pooling_identities':True,
        'fit_receipt_verified':True,'no_language_model_runtime_imported':True,
        'new_human_review_attestation':False,'original_H1_preserved':True,
        'results_sha256':file_digest(OUT/'results.json')})

if __name__=='__main__':
    mode=argparse.ArgumentParser(); mode.add_argument('action',choices=['prepare','fit','evaluate'])
    action=mode.parse_args().action
    before=read_json(lib.LEDGER)
    with BudgetSession(lib.LEDGER,'analysis',3600 if action=='fit' else 300,
                       'offline-diagnostics: '+action+'; saved responses only') as session, threadpool_limits(limits=1):
        if action=='prepare':
            prepare();write(OUT/'ledger_before.json',before)
        elif action=='fit': fit(session.start+min(session.allowance,3600)-10)
        else: evaluate()
    write(OUT/('BUDGET_'+action+'.json'),summary(lib.LEDGER))
    print(json.dumps({'action':action,'completed':True,'new_answers':0,'uploads':0}))
