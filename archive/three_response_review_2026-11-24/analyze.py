"""Explore three-response averaging using saved answers and frozen predictors only."""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from itertools import combinations
import csv
import hashlib
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
sys.path.insert(0, str(REPO / 'scripts'))

# This review must not load a language model, a tokenizer, or a GPU runtime.
class NoInferenceImports:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'transformers', 'huggingface_hub'}:
            raise RuntimeError('Language-model runtime imports are prohibited in this saved-data review')
        return None

sys.meta_path.insert(0, NoInferenceImports())
import numpy as np
from joblib.externals import cloudpickle
from prompt_fragility.execution_v2.budget import BudgetSession, summary
from prompt_fragility.inference import dual_readouts
from prompt_fragility.io import digest, file_digest, read_json, read_jsonl
import supplement_a_lib as lib

MAIN = lib.MAIN
SUP = lib.RUN
OUT = REPO / 'runs/three_response_review_2026-11-24'
FAMILIES = ('original', 'reorder', 'rename', 'template')
POLICIES = ('normalized_answer_v1', 'strict_final_v1')
SEED = 2026112401


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)


def interval(values, ix):
    values = np.asarray(values, dtype=float)
    return {'mean': float(values.mean()),
            'interval_95': np.quantile(values[ix].mean(axis=1), [.025, .975]).tolist()}


def measure(rows, ids, policy, n_per_family):
    result = []
    for sid in ids:
        rr = [r for r in rows if r['source_id'] == sid]
        assert Counter(r['family'] for r in rr) == {f:n_per_family for f in FAMILIES}
        assert all(r['role'] == 'measurement' for r in rr)
        acc = {f: np.mean([r['readouts'][policy]['correct'] for r in rr if r['family'] == f]) for f in FAMILIES}
        result.append(acc['original'] - np.mean([acc[f] for f in FAMILIES[1:]]))
    return np.asarray(result)


def compare(scores, y, ix):
    losses = {}; output = {}; gains = {}
    for method in ('single_primary', 'mean_of_three'):
        pred = {name: x[0] if method == 'single_primary' else x.mean(axis=0) for name,x in scores.items()}
        losses[method] = {name: (x-y)**2 for name,x in pred.items()}
        g = losses[method]['baseline'] - losses[method]['augmented']
        gains[method] = g
        output[method] = {
            'baseline_mse': float(losses[method]['baseline'].mean()),
            'augmented_mse': float(losses[method]['augmented'].mean()),
            'baseline_rmse_pp': float(100*np.sqrt(losses[method]['baseline'].mean())),
            'augmented_rmse_pp': float(100*np.sqrt(losses[method]['augmented'].mean())),
            'paired_gain': interval(g, ix), 'per_group_gain': g.tolist(),
            'positive_gain_groups': int((g>0).sum()), 'negative_gain_groups': int((g<0).sum())}
    benefit = {name: interval(losses['single_primary'][name]-losses['mean_of_three'][name],ix)
               for name in scores}
    interaction = gains['mean_of_three'] - gains['single_primary']
    close(interaction, (losses['single_primary']['augmented']-losses['mean_of_three']['augmented']) -
          (losses['single_primary']['baseline']-losses['mean_of_three']['baseline']))
    round_gains = (scores['baseline']-y)**2-(scores['augmented']-y)**2
    variances = {name: x.var(axis=0) for name,x in scores.items()}
    # Squared-error averaging identity: a generic variance reduction, not proof of extra information.
    close(gains['mean_of_three'], round_gains.mean(axis=0)+variances['augmented']-variances['baseline'])
    output.update(averaging_benefit_by_method=benefit,
        extra_benefit_from_averaging=interval(interaction,ix),
        gain_by_individual_response=[interval(g,ix) for g in round_gains],
        mean_loss_over_three_single_responses={name:float(np.mean((x-y)**2)) for name,x in scores.items()},
        squared_error_averaging_identity={
            'passed':True, 'mean_single_response_gain':float(round_gains.mean()),
            'baseline_prediction_variance':float(variances['baseline'].mean()),
            'augmented_prediction_variance':float(variances['augmented'].mean()),
            'variance_reduction_difference':float((variances['augmented']-variances['baseline']).mean())})
    return output


def influence(gains, ids):
    g = np.asarray(gains); n=len(g)
    loo = [{'excluded':[ids[i]], 'remaining_mean_gain':float((g.sum()-g[i])/(n-1))} for i in range(n)]
    pairs = [{'excluded':[ids[i],ids[j]], 'remaining_mean_gain':float((g.sum()-g[i]-g[j])/(n-2))}
             for i,j in combinations(range(n),2)]
    positive = [int(i) for i in np.argsort(g)[::-1] if g[i]>0]
    largest = []
    for k in (1,2):
        chosen = positive[:k]
        largest.append({'count':len(chosen), 'excluded':[ids[i] for i in chosen],
            'removed_sum_gain':float(g[chosen].sum()),
            'remaining_mean_gain':float((g.sum()-g[chosen].sum())/(n-len(chosen)))})
    return {'diagnostic_only_no_actual_exclusions':True, 'all_groups_mean_gain':float(g.mean()),
        'leave_one_out_range':[min(x['remaining_mean_gain'] for x in loo),max(x['remaining_mean_gain'] for x in loo)],
        'leave_two_out_range':[min(x['remaining_mean_gain'] for x in pairs),max(x['remaining_mean_gain'] for x in pairs)],
        'leave_one_out_positive':sum(x['remaining_mean_gain']>0 for x in loo),
        'leave_two_out_positive':sum(x['remaining_mean_gain']>0 for x in pairs),
        'positive_group_count':int((g>0).sum()), 'negative_group_count':int((g<0).sum()),
        'remove_largest_positive_contributors':largest, 'leave_one_out':loo, 'leave_two_out':pairs}


def run():
    plan = {'author':'Ruihan Sun', 'scope':'Post-results exploratory saved-data review, not an independent validation or replacement H1.',
        'questions':'The original 20 prespecified stability questions; no outcome-dependent filtering.',
        'aggregation':'Arithmetic mean of the three fixed per-response predictions, for both methods.',
        'primary_descriptive_view':'Combined old and Supplement A measurements under normalized_answer_v1.',
        'sensitivity_views':['old','new','combined'], 'parsers':list(POLICIES),
        'comparators':['single_primary','mean_of_three'], 'resampling':'10000 shared paired structure resamples',
        'bootstrap_seed':SEED, 'influence':'All 20 leave-one-out and all 190 leave-two-out subsets; no revised main estimate.',
        'uncertainty_scope':'Conditional on frozen models and saved responses; intervals are exploratory and unadjusted for selection or multiple views.',
        'fit_calls':0, 'language_model_calls':0, 'new_answers':0, 'uploads':0,
        'new_experiment_authorized':False, 'script_sha256':file_digest(Path(__file__))}
    write(OUT/'PLAN.json', plan)
    protected = {str(p.relative_to(REPO)):file_digest(p) for root in (MAIN,SUP) for p in root.rglob('*') if p.is_file()}
    write(OUT/'protected_before.json', protected)
    lib.inputs(SUP, history=True)
    receipt=read_json(MAIN/'analysis/predictions_frozen.json')
    for rel,h in receipt['files'].items(): assert file_digest(MAIN/'analysis'/rel)==h
    main_results=read_json(MAIN/'analysis/results.json')
    supplement_results=read_json(SUP/'analysis/results.json')
    assert file_digest(MAIN/'responses.jsonl')==main_results['main_responses_sha256']
    assert file_digest(MAIN/'stability/responses.jsonl')==main_results['stability_responses_sha256']
    assert file_digest(SUP/'responses.jsonl')==supplement_results['new_responses_sha256']
    ids=main_results['stability']['source_ids']
    assert len(ids)==len(set(ids))==20
    old=[r for r in read_jsonl(SUP/'old_measurements.jsonl') if r['source_id'] in ids]
    new=[r for r in read_jsonl(SUP/'responses.jsonl') if r['source_id'] in ids]
    extra=read_jsonl(MAIN/'stability/responses.jsonl')
    primary=[r for r in read_jsonl(MAIN/'responses.jsonl') if r['role']=='feature' and r['source_id'] in ids]
    assert len(old)==len(new)==640 and len(extra)==40 and len(primary)==20
    assert len({r['record_id'] for r in old+new+extra+primary})==1340
    assert len({r['sample_seed'] % 2**32 for r in old+new+extra+primary})==1340
    for r in old+new+extra+primary:
        assert r['synthetic'] is False and r['split']=='test'
        assert r['row_hash']==digest({k:v for k,v in r.items() if k!='row_hash'})
        assert r['readouts']==dual_readouts(r['response'],r['truncated'],r['gold'])
    for root,rows in ((MAIN,primary),(MAIN/'stability',extra)):
        for r in rows: assert file_digest(root/r['feature_path'])==r['feature_sha256']
    with (MAIN/'analysis'/receipt['models_file']).open('rb') as stream:
        bundle=cloudpickle.load(stream)['H1']
    frozen=read_json(MAIN/'analysis'/receipt['predictions_file'])['H1']
    test_rows=[bundle['rows'][sid] for sid in frozen['source_ids']]
    for name in ('baseline','augmented'): close(bundle[name](test_rows),frozen[name])
    pool={r['source_id']:r for r in read_jsonl(MAIN/'pool.jsonl') if r['family']=='original'}
    by_source=defaultdict(list)
    allowed=('source_id','record_id','structure_id','split','role','family','response','answer','observables','elapsed_s','feature_costs','direct_check_s')
    for raw in extra:
        sid=raw['source_id']; item={k:deepcopy(raw[k]) for k in allowed if k in raw}
        item.update({k:pool[sid][k] for k in ('n_atoms','n_premises','generation_mode')})
        item['observables'].update({k:pool[sid][k] for k in ('n_atoms','n_premises')})
        item['source_id']=sid+'::three-response-review::'+raw['record_id']
        with np.load(MAIN/'stability'/raw['feature_path'],allow_pickle=False) as arrays:
            bundle['input_cache'].values[item['source_id']]={k:np.asarray(arrays[k],dtype=float).reshape(-1).copy() for k in arrays.files}
        by_source[sid].append(item)
    assert sorted(by_source)==ids and all(len(rr)==2 for rr in by_source.values())
    rounds=[[bundle['rows'][sid] for sid in ids]] + [
        [sorted(by_source[sid],key=lambda r:r['record_id'])[j] for sid in ids] for j in (0,1)]
    assert all('gold' not in r and 'correct' not in r for rr in rounds for r in rr)
    scores={name:np.stack([bundle[name](rr) for rr in rounds]) for name in ('baseline','augmented')}
    for name,x in scores.items():
        assert x.shape==(3,20) and np.isfinite(x).all()
        close(np.ptp(x,axis=0),main_results['stability']['prediction_ranges'][name])
        close(bundle[name](test_rows),frozen[name])
    ix=np.random.default_rng(SEED).integers(20,size=(10000,20))
    output={'author':'Ruihan Sun','scope':plan['scope'],'source_ids':ids,
        'structure_ids':[pool[sid]['structure_id'] for sid in ids],
        'original_H1_preserved':True, 'refits':0,'language_model_calls':0,'new_answers':0,'uploads':0,
        'bootstrap_seed':SEED,'bootstrap_repetitions':10000,
        'predictions':{name:x.tolist() for name,x in scores.items()},'views':{}}
    assert len(set(output['structure_ids']))==20
    targets={}
    for view,rows in (('old',old),('new',new),('combined',old+new)):
        output['views'][view]={}; targets[view]={}
        for policy in POLICIES:
            y=measure(rows,ids,policy,16 if view=='combined' else 8)
            targets[view][policy]=y
            stats=compare(scores,y,ix)
            stats.update(targets=y.tolist(), measurement_answers=len(rows),
                influence=influence(stats['mean_of_three']['per_group_gain'],ids))
            output['views'][view][policy]=stats
    oldstats=output['views']['old'][POLICIES[0]]
    close(oldstats['mean_of_three']['paired_gain']['mean'],main_results['stability']['three_response_average_mse_gain'])
    close([v['mean'] for v in oldstats['gain_by_individual_response']],main_results['stability']['paired_mse_gain_by_response'])
    for policy in POLICIES:
        close(targets['combined'][policy],(targets['old'][policy]+targets['new'][policy])/2)
        for method in ('single_primary','mean_of_three'):
            g={view:np.array(output['views'][view][policy][method]['per_group_gain']) for view in targets}
            close(g['combined'],(g['old']+g['new'])/2)
            close(g['combined'][ix].mean(axis=1),(g['old'][ix].mean(axis=1)+g['new'][ix].mean(axis=1))/2)
    write(OUT/'results.json',output)
    with (OUT/'per_question.csv').open('x',newline='') as stream:
        fields=['source_id','structure_id','view','parser','target','baseline_primary','augmented_primary',
                'baseline_mean3','augmented_mean3','gain_primary','gain_mean3']
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for view in targets:
            for policy in POLICIES:
                v=output['views'][view][policy]
                for i,sid in enumerate(ids):
                    writer.writerow(dict(zip(fields,[sid,pool[sid]['structure_id'],view,policy,targets[view][policy][i],
                        scores['baseline'][0,i],scores['augmented'][0,i],scores['baseline'][:,i].mean(),scores['augmented'][:,i].mean(),
                        v['single_primary']['per_group_gain'][i],v['mean_of_three']['per_group_gain'][i]])))
    lib.verify_history(SUP)
    for rel,h in protected.items(): assert file_digest(REPO/rel)==h
    assert not any(k in sys.modules for k in ('torch','transformers','huggingface_hub'))
    write(OUT/'INTEGRITY.json',{'passed':True,'protected_files_unchanged':len(protected),
        'feature_files_verified':60,'measurement_answers':1280,'feature_answers':60,
        'old_stability_result_reproduced':True,'bootstrap_pooling_identity_passed':True,
        'squared_error_averaging_identity_passed':True,'no_language_model_runtime_imported':True,
        'refits':0,'new_answers':0,'uploads':0,'new_human_review_attestation':False,
        'results_sha256':file_digest(OUT/'results.json'),'script_sha256':file_digest(Path(__file__))})
    return {view:{policy:{k:v for k,v in data.items() if k in ('single_primary','mean_of_three','averaging_benefit_by_method','extra_benefit_from_averaging')}
                  for policy,data in views.items()} for view,views in output['views'].items()}


if __name__=='__main__':
    assert not OUT.exists(), 'Use a new review directory; never overwrite an earlier attempt.'
    before=read_json(lib.LEDGER)
    with BudgetSession(lib.LEDGER,'analysis',1800,'three-response-review: saved data, fixed predictions, paired comparison and influence diagnostics'):
        OUT.mkdir()
        write(OUT/'ledger_before.json',before)
        result=run()
    write(OUT/'BUDGET.json',summary(lib.LEDGER))
    # Compact output; full per-question gains are retained in the artifact.
    for view,policies in result.items():
        for policy,data in policies.items():
            print(json.dumps({'view':view,'parser':policy,
                'single_gain':data['single_primary']['paired_gain'],
                'mean3_gain':data['mean_of_three']['paired_gain'],
                'rmse_mean3':[data['mean_of_three'][k] for k in ('baseline_rmse_pp','augmented_rmse_pp')],
                'averaging_benefit':data['averaging_benefit_by_method'],
                'extra_benefit':data['extra_benefit_from_averaging']},allow_nan=False))
