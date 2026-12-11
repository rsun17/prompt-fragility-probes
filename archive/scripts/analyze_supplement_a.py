"""Re-evaluate frozen predictions using Supplement A; no fitting or model calls."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

import supplement_a_lib as lib
from prompt_fragility import inference as legacy
from prompt_fragility.io import digest, file_digest, read_json, read_jsonl, write_json
from prompt_fragility.execution_v2.budget import BudgetSession, summary


def targets(rows, ids, per_family, policy='normalized_answer_v1'):
    if len({r['record_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate measurements')
    if set(r['source_id'] for r in rows) != set(ids):
        raise ValueError('Whole fixed test set required')
    matrix = []
    for sid in ids:
        rr = [r for r in rows if r['source_id']==sid]
        if any(r['role']!='measurement' for r in rr) or Counter(r['family'] for r in rr) != Counter({f:per_family for f in ('original',*lib.FAMILIES)}):
            raise ValueError('Incomplete or unbalanced measurement panel')
        acc = {f:np.mean([r['readouts'][policy]['correct'] for r in rr if r['family']==f])
               for f in ('original',*lib.FAMILIES)}
        delta = [acc['original']-acc[f] for f in lib.FAMILIES]
        matrix.append([np.mean(delta), *delta])
    return np.asarray(matrix, dtype=float)


def indices(n):
    return np.random.default_rng(2026112205).integers(n,size=(10000,n))


def paired(pred, y, ix):
    b = np.asarray(pred['baseline']); a = np.asarray(pred['augmented'])
    if b.shape != y.shape or a.shape != y.shape or not np.isfinite([b,a,y]).all():
        raise ValueError('Finite aligned predictions and targets required')
    gains = (b-y)**2-(a-y)**2
    bm = float(np.mean((b-y)**2)); am = float(np.mean((a-y)**2))
    ci = np.quantile(gains[ix].mean(axis=1),[.025,.975]).tolist()
    return {'baseline_mse':bm,'augmented_mse':am,'baseline_rmse_pp':100*bm**.5,
        'augmented_rmse_pp':100*am**.5,'paired_mse_improvement':float(gains.mean()),'interval_95':ci,
        'interpretation':('supplement_favors_augmented' if ci[0]>0 else 'supplement_favors_baseline' if ci[1]<0 else 'inconclusive'),
        'targets':y.tolist(),'per_group_improvement':gains.tolist(),
        'all_frozen_baseline_mse':{k:float(np.mean((np.array(v)-y)**2)) for k,v in pred.get('baselines',{}).items()}}


def count_answers(rows):
    return {'answers':len(rows),'correct':sum(r['correct'] for r in rows),
        'readable_wrong':sum(r['answer'] is not None and not r['correct'] for r in rows),
        'truncated':sum(r['truncated'] for r in rows),
        'other_unreadable':sum(r['answer'] is None and not r['truncated'] for r in rows)}


def validate_readouts(rows):
    for r in rows:
        if r.get('row_hash') != digest({k:v for k,v in r.items() if k!='row_hash'}):
            raise ValueError('Saved response hash changed')
        parsed = legacy.dual_readouts(r['response'],r['truncated'],r['gold'])
        if parsed != r['readouts'] or any(r[k]!=parsed['normalized_answer_v1'][k] for k in ('answer','correct','error_type')):
            raise ValueError('Saved answer fails frozen parser replay')


def check_old(rows, predictions, recorded):
    validate_readouts(rows)
    ids=predictions['H1']['source_ids']; matrix=targets(rows,ids,8); y=matrix[:,0]
    ix=indices(len(ids)); got=paired(predictions['H1'],y,ix)
    for k in ('baseline_mse','augmented_mse','paired_mse_improvement','interval_95','targets'):
        if not np.allclose(got[k],recorded['H1'][k],rtol=0,atol=1e-12):
            raise ValueError('Original H1 failed independent reproduction: '+k)
    for j,f in enumerate(lib.FAMILIES):
        h=paired(predictions['H2_'+f],matrix[:,j+1],ix)
        for k in ('baseline_mse','augmented_mse','paired_mse_improvement','interval_95','targets'):
            if not np.allclose(h[k],recorded['H2'][f][k],rtol=0,atol=1e-12):
                raise ValueError('Original H2 failed reproduction: '+f+'/'+k)
    return {'passed':True,'independent_questions':len(ids),'measurement_answers':len(rows),'H1':got,'all_H2_reproduced':True,
            'model_calls':0,'refits':0}


def noise(halves, ix):
    a,b=halves
    out={}
    for j,name in enumerate(('mean',*lib.FAMILIES)):
        center=(a[:,j]+b[:,j])/2; q=(a[:,j]-b[:,j])**2/4
        var=np.var(center,ddof=1); vv=np.var(center[ix],axis=1,ddof=1)
        good=vv>0; ratios=q[ix].mean(axis=1)[good]/vv[good]
        out[name]={'ratio':float(q.mean()/var) if var>0 else None,
            'reason':None if var>0 else 'zero_variance',
            'interval_95':np.quantile(ratios,[.025,.975]).tolist() if len(ratios) else None,
            'undefined_resamples':int((~good).sum()),'mean_absolute_half_difference_pp':100*float(np.abs(a[:,j]-b[:,j]).mean()),
            'reference':.5,'role':'diagnostic_only','blocks_H1':False}
    return out


def compute(old, new, predictions):
    ids=predictions['H1']['source_ids']; ix=indices(len(ids))
    if set(r['record_id'] for r in old)&set(r['record_id'] for r in new):
        raise ValueError('Old and new measurements overlap')
    for k in ('H1',*[f'H2_{f}' for f in lib.FAMILIES]):
        if predictions[k]['source_ids']!=ids:
            raise ValueError('Shared group resampling requires identical source ordering')
    views={'old':old,'new':new,'combined':old+new}; matrices={}; output={}
    halves={'old':(('A',),('B',)),'new':(('C',),('D',)), 'combined':(('A','C'),('B','D'))}
    for name,rr in views.items():
        n=16 if name=='combined' else 8
        matrix=targets(rr,ids,n); matrices[name]=matrix
        h1=paired(predictions['H1'],matrix[:,0],ix)
        h2={f:paired(predictions['H2_'+f],matrix[:,j+1],ix) for j,f in enumerate(lib.FAMILIES)}
        joint=np.mean([h2[f]['per_group_improvement'] for f in lib.FAMILIES],axis=0)
        counts={f:count_answers([r for r in rr if r['family']==f]) for f in ('original',*lib.FAMILIES)}
        denom=counts['original']['answers']; orig=counts['original']; errors={}
        for f in lib.FAMILIES:
            c=counts[f]
            errors[f]={'decline_pp':100*(orig['correct']-c['correct'])/denom,
                'readable_wrong_increase_pp':100*(c['readable_wrong']-orig['readable_wrong'])/denom,
                'unreadable_increase_pp':100*((c['truncated']+c['other_unreadable'])-(orig['truncated']+orig['other_unreadable']))/denom}
        hs=[targets([r for r in rr if r['block'] in block],ids,n//2) for block in halves[name]]
        output[name]={'H1':h1,'H2':h2,'H2_joint':{'role':'exploratory','mean_paired_mse_improvement':float(joint.mean()),
            'interval_95':np.quantile(joint[ix].mean(axis=1),[.025,.975]).tolist(),'shared_group_resampling':True},
            'family_mean_decline_pp':{f:100*float(matrix[:,j+1].mean()) for j,f in enumerate(lib.FAMILIES)},
            'largest_estimated_family_decline_pp':(100*matrix[:,1:].max(axis=1)).tolist(),
            'opposing_family_direction_groups':int(((matrix[:,1:].min(axis=1)<0)&(matrix[:,1:].max(axis=1)>0)).sum()),
            'measurement_diagnostics':noise(hs,ix),'answer_counts':count_answers(rr),'family_counts':counts,
            'error_decomposition_pp':errors,'strict_parser_H1':paired(predictions['H1'],targets(rr,ids,n,'strict_final_v1')[:,0],ix),
            'strict_correct':sum(r['readouts']['strict_final_v1']['correct'] for r in rr)}
    if not np.allclose(matrices['combined'],(matrices['old']+matrices['new'])/2,atol=1e-12,rtol=0):
        raise ValueError('Pooled targets failed equal-batch identity')
    gains={v:np.asarray(o['H1']['per_group_improvement']) for v,o in output.items()}
    if not np.allclose(gains['combined'],(gains['old']+gains['new'])/2,atol=1e-12,rtol=0):
        raise ValueError('Pooled paired gains failed identity')
    if not np.allclose(gains['combined'][ix].mean(axis=1),(gains['old'][ix].mean(axis=1)+gains['new'][ix].mean(axis=1))/2,atol=1e-12,rtol=0):
        raise ValueError('Bootstrap gains failed shared-index identity')
    return {'primary_view':'combined','source_ids':ids,'independent_questions':len(ids),'views':output,
        'old_new_target_mean_absolute_difference_pp':100*float(np.abs(matrices['old'][:,0]-matrices['new'][:,0]).mean()),
        'pooling_identities_passed':True,'bootstrap_repetitions':10000,'bootstrap_seed':2026112205,
        'bootstrap_indices_sha256':__import__('hashlib').sha256(ix.tobytes()).hexdigest(),
        'refits':0,'model_calls':0,'original_H1_replaced':False,
        'scope':'Post-results supplementary measurement refinement; 36 existing test questions and fixed predictions.'}


def make_figures(out,result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=('old','new','combined'); fig,ax=plt.subplots(figsize=(6.5,3.3))
    for j,name in enumerate(names):
        h=result['views'][name]['H1']; x=h['paired_mse_improvement']; lo,hi=h['interval_95']
        ax.errorbar(x,j,xerr=[[x-lo],[hi-x]],fmt='o',capsize=4)
    ax.axvline(0,color='gray',ls='--');ax.set_yticks(range(3),['Old 32','New 32','Combined 64 (primary supplement)'])
    ax.set_xlabel('Baseline MSE minus augmented MSE; positive favors hidden states')
    fig.tight_layout();fig.savefig(out/'paired_comparison.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.5,3.3));x=np.arange(3)
    for j,name in enumerate(names):
        values=result['views'][name]['family_mean_decline_pp']
        ax.bar(x+(j-1)*.25,[values[f] for f in lib.FAMILIES],width=.25,label=name)
    ax.set_xticks(x,lib.FAMILIES);ax.axhline(0,color='gray',lw=1)
    ax.set_ylabel('Mean accuracy decline (percentage points)');ax.legend()
    fig.tight_layout();fig.savefig(out/'family_changes.png',dpi=180);plt.close(fig)


def analyze(root):
    root=Path(root); package,config,schedule=lib.inputs(root,history=True)
    rows=lib.validated_rows(root,schedule,config)
    if len(rows)!=lib.TOTAL:
        raise ValueError('Complete all 1152 new answers before scientific analysis')
    out=root/'analysis'
    if out.exists():
        raise ValueError('Preserve existing analysis; do not overwrite an attempt')
    old=read_jsonl(root/'old_measurements.jsonl'); predictions=read_json(root/'predictions.json')
    validate_readouts(rows); old_check=check_old(old,predictions,read_json(lib.MAIN/'analysis/results.json'))
    result=compute(old,rows,predictions)
    result.update(author='Ruihan Sun',package_hash=package['package_hash'],
        new_responses_sha256=file_digest(root/'responses.jsonl'),old_only_check=old_check,
        old_stability_reference='../../signed_main_120_2026-11-22/analysis/results.json',
        budget_at_analysis=summary(lib.LEDGER),uploads=0)
    out.mkdir();write_json(out/'results.json',result);make_figures(out,result)
    text=['# Supplement A results','','Author: Ruihan Sun.','',result['scope'],'',
      'Original H1 remains unchanged. This extension was planned after the original results were observed.','',
      '| Measurements per question | Baseline MSE | Augmented MSE | Paired improvement | 95% interval |',
      '|---|---:|---:|---:|---|']
    for name in ('old','new','combined'):
        h=result['views'][name]['H1'];text.append(f"| {name} ({64 if name=='combined' else 32}) | {h['baseline_mse']:.8f} | {h['augmented_mse']:.8f} | {h['paired_mse_improvement']:.8f} | {h['interval_95']} |")
    text += ['', 'Primary supplementary interpretation: '+result['views']['combined']['H1']['interpretation']+'.','',
      '![Paired comparison](paired_comparison.png)','![Family changes](family_changes.png)','',
      'All following diagnostics use the same 36 test questions. The 0.5 reference does not decide admission or stopping.','',
      '| View | Mean-target noise ratio | Ratio 95% interval | Mean absolute half difference (pp) |',
      '|---|---:|---|---:|']
    for name in ('old','new','combined'):
        d=result['views'][name]['measurement_diagnostics']['mean']
        text.append(f"| {name} | {d['ratio']} | {d['interval_95']} | {d['mean_absolute_half_difference_pp']:.3f} |")
    text += ['',f"Old-versus-new mean absolute target difference: {result['old_new_target_mean_absolute_difference_pp']:.3f} percentage points.",'',
      '| View | Normalized correct / total | Strict correct / total | Readable wrong | Truncated | Other unreadable |',
      '|---|---:|---:|---:|---:|---:|']
    for name in ('old','new','combined'):
        v=result['views'][name];d=v['answer_counts']
        text.append(f"| {name} | {d['correct']}/{d['answers']} | {v['strict_correct']}/{d['answers']} | {d['readable_wrong']} | {d['truncated']} | {d['other_unreadable']} |")
    text += ['', '| View | Family | Decline (pp) | Readable-wrong increase (pp) | Unreadable increase (pp) |',
      '|---|---|---:|---:|---:|']
    for name in ('old','new','combined'):
        for f,d in result['views'][name]['error_decomposition_pp'].items():
            text.append(f"| {name} | {f} | {d['decline_pp']:.3f} | {d['readable_wrong_increase_pp']:.3f} | {d['unreadable_increase_pp']:.3f} |")
    text += ['', '| View | Exploratory joint H2 gain | 95% interval | Strict-parser H1 gain | 95% interval |',
      '|---|---:|---|---:|---|']
    for name in ('old','new','combined'):
        v=result['views'][name];h=v['H2_joint'];s=v['strict_parser_H1']
        text.append(f"| {name} | {h['mean_paired_mse_improvement']:.8f} | {h['interval_95']} | {s['paired_mse_improvement']:.8f} | {s['interval_95']} |")
    text += ['', 'Full per-family H2, noise diagnostics, per-question worst-family estimates and their shared-bootstrap details are in results.json. No predictor was refitted. Existing stability results were not replaced.','',
      'Intervals condition on the fixed predictors and finite measurements. The same 36 test questions are reused. More precise evaluation does not establish generalization to new questions, resolve training noise or establish a causal mechanism. Error-category decompositions are descriptive. No outcome-based stopping or sample replacement was used.']
    (out/'REPORT.md').write_text('\n'.join(text)+'\n')
    lib.verify_history(root)
    write_json(out/'INTEGRITY.json',{'passed':True,'protected_files':len(read_json(root/'protected_before.json')),
        'new_answers':len(rows),'original_H1_preserved':True,'outputs':{p.name:file_digest(p) for p in out.iterdir() if p.is_file()},
        'new_human_review_attestation':False,'uploads':0})
    return {'report':str(out/'REPORT.md'),'primary_supplement':result['views']['combined']['H1']['interpretation']}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=lib.RUN)
    args=p.parse_args()
    with BudgetSession(lib.LEDGER,'analysis',3600,'supplement-a-analysis: fixed predictions and combined primary comparison'):
        answer=analyze(args.root)
    answer['budget']=summary(lib.LEDGER)
    print(json.dumps(answer,indent=2,allow_nan=False))
