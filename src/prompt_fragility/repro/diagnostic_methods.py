"""Frozen exploratory diagnostic fitting and evaluation functions."""
from collections import Counter
import time
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from prompt_fragility.learning import _fit, _folds, _preprocess
TASKS=("current_correctness", "readable_wrong_increase", "invalid_increase")
FAMILIES=("original", "reorder", "rename", "template")
POLICIES=("normalized_answer_v1", "strict_final_v1")
ALPHAS=(.1,1,10,100,1000)
LAYERS=(9,18,27,36)
SEED=2026112402

def close(a, b):
    np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)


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

