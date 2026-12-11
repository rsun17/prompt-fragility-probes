"""Independent saved-data arithmetic and an English diagnostic report."""
from collections import Counter
from copy import deepcopy
import csv
import json
import numpy as np
from joblib.externals import cloudpickle
from sklearn.metrics import roc_auc_score
import analyze as a

def verify_interval(values, recorded, indices):
    values=np.asarray(values)
    a.close(recorded['mean'],sum(values)/len(values))
    means=np.sum(values[indices],axis=1)/indices.shape[1]
    a.close(recorded['interval_95'],np.percentile(means,[2.5,97.5]))

def independent_targets(raw,ids,policy,count):
    # A separate count-based construction, not the production decomposition helper.
    result={k:[] for k in a.TASKS[1:]};family={f:{k:[] for k in ('decline',*a.TASKS[1:])} for f in a.FAMILIES[1:]}
    for sid in ids:
        bins={f:Counter() for f in a.FAMILIES}
        for r in raw:
            if r['source_id']!=sid: continue
            item=r['readouts'][policy]
            category='correct' if item['correct'] else 'wrong' if item['answer'] is not None else 'invalid'
            bins[r['family']][category]+=1
        assert all(sum(v.values())==count for v in bins.values())
        values=[]
        for f in a.FAMILIES[1:]:
            b,t=bins['original'],bins[f]
            decline=(b['correct']-t['correct'])/count
            w=(t['wrong']-b['wrong'])/count;u=(t['invalid']-b['invalid'])/count
            a.close(decline,w+u);values.append((w,u))
            for k,v in zip(('decline',*a.TASKS[1:]),(decline,w,u)):family[f][k].append(v)
        for j,k in enumerate(a.TASKS[1:]): result[k].append(sum(v[j] for v in values)/3)
    return {k:np.array(v) for k,v in result.items()},family

def independent_compare(pred,y,stats,ix,binary):
    losses={}
    for name,p in pred.items():
        p=np.asarray(p);losses[name]=np.square(y-p)
        a.close(stats['models'][name]['mse'],sum(losses[name])/len(y))
        a.close(stats['models'][name]['rmse_pp'],100*np.sqrt(np.mean(losses[name])))
        if binary:
            a.close(stats['models'][name]['accuracy_at_half'],np.mean((p>=.5)==y))
            if len(set(y))==2:a.close(stats['models'][name]['auroc'],roc_auc_score(y,p))
    for method in ('hidden_only','augmented'):
        gain=losses['baseline']-losses[method];record=stats['comparisons'][method]
        verify_interval(gain,record,ix);a.close(gain,record['per_group_gain'])
        loo=[np.delete(gain,i).mean() for i in range(len(y))]
        a.close([min(loo),max(loo)],record['leave_one_out_gain_range'])
        assert sum(v>0 for v in loo)==record['leave_one_out_positive']

def run():
    r=a.read_json(a.OUT/'results.json');p=a.read_json(a.OUT/'predictions.json');ids=p['source_ids']
    allraw=a.read_jsonl(a.MAIN/'responses.jsonl');new=a.read_jsonl(a.SUP/'responses.jsonl')
    features={v['source_id']:v for v in allraw if v['role']=='feature'}
    old=[v for v in allraw if v['split']=='test' and v['role']=='measurement']
    ix=np.random.default_rng(a.SEED).integers(36,size=(10000,36))
    checked=0
    for policy in a.POLICIES:
        y=np.array([float(features[sid]['readouts'][policy]['correct']) for sid in ids])
        stats=r['correctness'][policy];a.close(y,stats['targets'])
        independent_compare(p['tasks'][a.TASKS[0]],y,stats,ix,True);checked+=1
        valid=np.array([features[sid]['readouts'][policy]['answer'] is not None for sid in ids]);n=int(valid.sum())
        rx=np.random.default_rng(a.SEED+1).integers(n,size=(10000,n))
        independent_compare({k:np.array(v)[valid] for k,v in p['tasks'][a.TASKS[0]].items()},y[valid],stats['readable_only'],rx,True);checked+=1
        for view,rr,count in (('old',old,8),('new',new,8),('combined',old+new,16)):
            target,family=independent_targets(rr,ids,policy,count)
            out=r['failure_sources'][view][policy]
            for k,y in target.items():
                a.close(y,out[k]['targets']);independent_compare(p['tasks'][k],y,out[k],ix,False);checked+=1
            for f,values in family.items():
                for k,v in values.items():verify_interval(100*np.array(v),out['descriptive_changes_pp'][f][k],ix)
            for k in ('decline',*a.TASKS[1:]):
                verify_interval(100*np.mean([family[f][k] for f in a.FAMILIES[1:]],axis=0),out['descriptive_changes_pp']['mean'][k],ix)
    receipt=a.read_json(a.OUT/'FIT_RECEIPT.json')
    for rel,h in receipt['files'].items():assert a.file_digest(a.OUT/rel)==h
    assert a.read_json(a.OUT/'BASELINE_TRANSPARENCY_FREEZE.json')['predictions_sha256']==a.file_digest(a.OUT/'baseline_class_predictions.json')
    with (a.OUT/'diagnostic_models.pkl').open('rb') as f:models=cloudpickle.load(f)
    test=[v for v in a.inputs() if v['split']=='test']
    poisoned=deepcopy(test)
    for v in poisoned:
        v.update(gold='POISONED',correct=True,readouts={'POISONED':True},future_outcome=-999)
        v['observables']['gold']=999;v['observables']['future_outcome']=-999
    for task,methods in models.items():
        for name,m in methods.items():
            a.close(m(test),p['tasks'][task][name]);a.close(m(poisoned),p['tasks'][task][name])
    selections=a.read_json(a.OUT/'selection.json')
    for task,s in selections.items():
        winner=min(s['baseline_candidates'],key=lambda v:v['validation_mse'])
        assert winner['spec']==s['baseline_spec']
        for h in s['hidden_models'].values():
            assert min(h['candidates'],key=lambda v:v['validation_mse'])['spec']==h['selected']
        assert set(s['training_ids']).isdisjoint(s['validation_ids'])
        assert set(ids).isdisjoint(s['training_ids']+s['validation_ids'])
        held=[]
        for f in s['folds']:
            assert set(f['train']).isdisjoint(f['held']);held+=f['held']
        assert sorted(held)==sorted(s['training_ids'])
    protected=a.read_json(a.OUT/'protected_before.json')
    for rel,h in protected.items():assert a.file_digest(a.REPO/rel)==h
    assert not {'torch','transformers','huggingface_hub'}.intersection(a.sys.modules)

    # Transparent evaluation of the baseline classes frozen before test evaluation.
    classes=a.read_json(a.OUT/'baseline_class_predictions.json');bench={}
    for task in a.TASKS:
        data=r['correctness'][a.POLICIES[0]] if task==a.TASKS[0] else r['failure_sources']['combined'][a.POLICIES[0]][task]
        y=np.array(data['targets']);aug=np.array(p['tasks'][task]['augmented']);bench[task]={}
        for name,item in classes[task].items():
            v=np.array(item['predictions']);gain=(v-y)**2-(aug-y)**2
            bench[task][name]={'spec':item['spec'],'validation_mse':item['validation_mse'],
                'test_mse':float(np.mean((v-y)**2)),'augmented_vs_this_baseline':a.interval(gain,ix)}
    a.write(a.OUT/'BASELINE_TRANSPARENCY_RESULTS.json',bench)
    # Save one simple, reviewable table. No model is chosen from this table.
    with (a.OUT/'comparisons.csv').open('x',newline='') as f:
        writer=csv.writer(f);writer.writerow(['task','view','parser','n','baseline_mse','hidden_only_mse','augmented_mse','augmented_gain','ci_low','ci_high'])
        for policy,d in r['correctness'].items():
            g=d['comparisons']['augmented'];writer.writerow([a.TASKS[0],'primary_response',policy,d['n'],*[d['models'][k]['mse'] for k in ('baseline','hidden_only','augmented')],g['mean'],*g['interval_95']])
        for view,policies in r['failure_sources'].items():
            for policy,d in policies.items():
                for task in a.TASKS[1:]:
                    g=d[task]['comparisons']['augmented'];writer.writerow([task,view,policy,d[task]['n'],*[d[task]['models'][k]['mse'] for k in ('baseline','hidden_only','augmented')],g['mean'],*g['interval_95']])
    a.write(a.OUT/'VERIFICATION.json',{'passed':True,'independently_recomputed_comparison_sets':checked,
        'independent_count_based_decomposition':True,'all_paired_intervals_reproduced':True,
        'class_winners_match_validation_selection':True,'folds_and_split_isolation_passed':True,
        'frozen_model_predictions_reproduced':True,'outcome_poisoning_has_no_effect_on_predictions':True,
        'protected_files_unchanged':len(protected),'language_model_calls':0,'new_answers':0,'uploads':0,
        'results_sha256':a.file_digest(a.OUT/'results.json'),'verification_script_sha256':a.file_digest(__file__)})
    return r,bench

def report(r,bench):
    normal=a.POLICIES[0];cur=r['correctness'][normal];both=r['failure_sources']['combined'][normal]
    def ci(g):return f"{g['mean']:+.6f} [{g['interval_95'][0]:+.6f}, {g['interval_95'][1]:+.6f}]"
    lines=['# Offline correctness and failure-source diagnostics','', 'Author: Ruihan Sun.','',
        '## Finding','',
        'Neither diagnostic establishes incremental predictive value from the saved answer hidden states. Current-answer correctness shows a weak ranking signal but no improvement in probability error or threshold accuracy. Decomposing future degradation does not uncover a robust hidden-state advantage: readable-wrong increases are predicted less accurately by the augmented method, while invalid-output increases are essentially tied. These are exploratory findings on previously examined test structures, not a replacement for the original H1.','',
        '## Scope and method','',
        'All 120 original structures retain their original 60/24/36 training/validation/test split. Each predictor uses one already saved original feature response per question. Current correctness has one binary outcome per response. Failure-source targets use the existing 3,840 main measurement responses and 1,152 Supplement A responses; the primary diagnostic test view pools 2,304 measurements on the same 36 test structures. Additional measurement responses improve measurement, not the number of independent questions. The 40 stability responses are not used.','',
        'New small diagnostic predictors were fitted locally; the language model was never loaded or called. The baseline search includes the original constant, observable ridge, observable tree, and answer-text-plus-observable ridge grids. Training uses 60 structures; validation uses 24. Hidden-only ridge and a grouped three-fold out-of-fold residual correction use layers 9/18/27/36 and regularization 0.1/1/10/100/1000. Inputs are restricted to original response text, approved confidence/length/difficulty fields, and saved representations. Gold answers and future outcomes are excluded. Test predictions were frozen before computing these diagnostic outcomes; earlier test results were already known.','',
        'For current correctness, ridge predictions are clipped to [0,1]. All methods, including hidden-only, receive the same obvious scoring rule: an invalid current response has probability zero of operational correctness. Thus readability alone cannot create an unfair hidden-state advantage. The baseline selected on validation was the constant training correctness rate (0.70 for readable responses, zero for invalid ones). A separate fixed reference uses the training readable-response accuracy (0.84); each already-searched baseline class winner is also reported. These references were frozen before this diagnostic test evaluation and do not change the primary selected comparator.','',
        'Primary loss is Brier score for current correctness (squared probability error) and MSE for the two signed rate changes. Lower is better. Paired gain is baseline loss minus augmented loss; positive favors hidden states. There are 10,000 shared paired structure resamples, seed 2026112402, conditional on fitted models and observed responses. Intervals are exploratory, unadjusted for multiple analyses or post-results selection. They omit training/model-selection uncertainty.','',
        '## 1. Current-answer correctness','',
        f"On the 36 test responses, {cur['counts']['correct']} are correct, {cur['counts']['readable_wrong']} contain a readable wrong answer, and {cur['counts']['invalid']} are invalid under normalized scoring.",'',
        '| Predictor | Brier score (lower better) | Accuracy at probability 0.5 | AUROC |',
        '|---|---:|---:|---:|']
    for name,d in cur['models'].items():lines.append(f"| {name} | {d['brier']:.6f} | {d['accuracy_at_half']:.1%} | {d['auroc']:.3f} |")
    lines += ['',f"Augmented gain: {ci(cur['comparisons']['augmented'])}.",
        f"Hidden-only gain: {ci(cur['comparisons']['hidden_only'])}.",'',
        'All three methods label every normalized-readable test response as correct at the 0.5 threshold. Their equal 75% classification accuracy therefore does not establish useful wrong-answer detection. Hidden states change probability rankings but do not demonstrate improved probability estimates.','',
        f"Among the 32 readable test responses, baseline AUROC is 0.500, hidden-only AUROC is {cur['readable_only']['models']['hidden_only']['auroc']:.3f}, and augmented AUROC is {cur['readable_only']['models']['augmented']['auroc']:.3f}. The augmented Brier gain is {ci(cur['readable_only']['comparisons']['augmented'])}. This subset is a diagnostic, not a new training population or a revised H1. A weak ranking point estimate on only nine readable errors does not establish a reliable extra signal.",'',
        'Under strict scoring, the same normalized-trained predictions are evaluated against a different target. The augmented all-response Brier gain is '+ci(r['correctness'][a.POLICIES[1]]['comparisons']['augmented'])+'. This includes target/scoring mismatch and is not a separately trained strict-scoring correctness study.','',
        '## 2. Where does degradation come from?','',
        'Each measurement is assigned to exactly one category: correct, readable wrong, or invalid (truncated or rejected by the frozen parser). For every question and rewrite family, accuracy decline equals the increase in readable-wrong rate plus the increase in invalid rate. Denominators retain all assigned responses. No unknown answer is inferred from prose, and invalid outputs are not assumed to be semantically correct or incorrect.','',
        '| Rewrite family | Accuracy decline (pp) | Readable-wrong increase (pp) | Invalid-output increase (pp) |',
        '|---|---:|---:|---:|']
    for f,d in both['descriptive_changes_pp'].items():lines.append(f"| {f} | {d['decline']['mean']:+.2f} | {d['readable_wrong_increase']['mean']:+.2f} | {d['invalid_increase']['mean']:+.2f} |")
    lines += ['',
        'The template comparison has 576 original and 576 rewritten measurements: correct answers fall from 396 to 361, readable wrong answers rise from 133 to 152, and invalid outputs rise from 47 to 63. The 6.08 pp observed decline therefore comprises 3.30 pp more readable wrong answers and 2.78 pp more invalid outputs. This is an accounting identity under the scoring rules, not causal attribution or evidence that all missing answers had correct reasoning.','',
        'The exploratory interval for template total decline is '+str(both['descriptive_changes_pp']['template']['decline']['interval_95'])+' pp; the separate readable-wrong and invalid component intervals both include zero. The overall mean decline is '+str(both['descriptive_changes_pp']['mean']['decline']['interval_95'])+' pp at its interval endpoints. Family contrasts and their many views were not multiplicity-adjusted. Treat the template pattern as descriptive evidence worth explaining, not a newly confirmed general finding.','',
        '## 3. Can hidden states predict either source better?','',
        '| Target, combined normalized measurements | Baseline RMSE (pp) | Hidden-only RMSE (pp) | Augmented RMSE (pp) | Augmented MSE gain and 95% interval |',
        '|---|---:|---:|---:|---|']
    for task in a.TASKS[1:]:
        d=both[task];ms=d['models']
        lines.append(f"| {task} | {ms['baseline']['rmse_pp']:.2f} | {ms['hidden_only']['rmse_pp']:.2f} | {ms['augmented']['rmse_pp']:.2f} | {ci(d['comparisons']['augmented'])} |")
    lines += ['',
        'For readable-wrong increases, the augmented point estimate is worse on both the old and the new measurement batches. On the combined view, 22 of 36 groups favor the baseline and all 36 leave-one-out mean gains remain negative. The normalized exploratory interval excludes zero in the baseline direction, but strict scoring makes the interval cross zero. This supports a limited negative diagnostic, not a universal impossibility claim.','',
        'For invalid-output increases, the augmented improvement is tiny, with 18 groups favoring each method. Old and new batches give opposite point directions. Hidden-only has a slightly lower point loss, but its interval includes zero; this is not evidence of additional value over the strong baseline.','',
        '| Target | Measurement view | Parser | Augmented gain and 95% interval |',
        '|---|---|---|---|']
    for view,policies in r['failure_sources'].items():
        for policy,d in policies.items():
            for task in a.TASKS[1:]: lines.append(f"| {task} | {view} | {policy} | {ci(d[task]['comparisons']['augmented'])} |")
    lines += ['', '## Baseline transparency','',
        'Each baseline class below is selected using its validation loss, not test loss. This table is descriptive; no test-set winner replaces the fixed comparator. MSE values across different targets are not comparable as difficulty measures.','',
        '| Task | Baseline class | Validation loss | Test loss | Augmented gain against this class |',
        '|---|---|---:|---:|---|']
    for task,classes in bench.items():
        for name,v in classes.items():lines.append(f"| {task} | {name} | {v['validation_mse']:.6f} | {v['test_mse']:.6f} | {ci(v['augmented_vs_this_baseline'])} |")
    lines += ['', '## Decision on collecting new questions','',
        'Do not prioritize a new-question run solely to seek a positive hidden-state result from these diagnostics. The pre-analysis criterion was a coherent incremental advantage over strong baselines, surviving simple scoring and influence checks; no target meets it. A fresh 32-question run would add independent evaluation cases, but would not repair the limited 60-question training set or guarantee sufficient precision. More repetitions on these same test questions would not independently validate a new research claim.','',
        'The course report can now emphasize the original incremental-value question, its inconclusive main result, the fixed-predictor supplementary measurements, and the observed boundaries from response instability, scoring rules, and distinct failure sources. These diagnostics make the interpretation more specific: current-answer correctness does not provide a successful positive control under this protocol, and removing invalid-output changes from the degradation target does not reveal an advantage. They do not prove an absence of information in the model, nor establish why the original H1 did not succeed.','',
        'For later publication, an independently specified boundary-replication study or a better-powered training-size study could be valuable even without an expected positive result. It would need fresh structures, a fixed small comparison set, an explicit practical effect and precision target, and eventually another model or task. Such data collection requires a separate protocol and authorization; it is not started here.','',
        '## Verification and accounting','',
        'Independent count-based target reconstruction reproduced all 16 comparison sets, their paired intervals, decomposition identities, and influence checks. Frozen models reproduce saved predictions even when irrelevant gold/future-outcome fields are deliberately poisoned. Selection agrees with validation losses; grouped folds isolate structures. All protected historical files remain unchanged. No language-model runtime was imported, no answers were generated, no files were uploaded, and no new manual-review attestation was created.','']
    budget=a.summary(a.lib.LEDGER);before=a.read_json(a.OUT/'ledger_before.json')
    original=sum(v['charged_s'] for v in before['sessions'])
    lines += [f"Recorded diagnostic machine execution, including verification: {budget['charged_s']-original:.3f} seconds. Cumulative project runtime: {budget['charged_s']/3600:.5f} hours; remaining to the 60-hour plan: {budget['remaining_to_plan_s']/3600:.5f} hours; remaining to the 65-hour hard cap: {budget['remaining_to_hard_cap_s']/3600:.5f} hours. Human coding/reading time is not measured model execution.",'',
        'Artifacts: PLAN.json, FIT_RECEIPT.json, selection.json, predictions.json, results.json, comparisons.csv, BASELINE_TRANSPARENCY_RESULTS.json, INTEGRITY.json, and VERIFICATION.json.']
    (a.OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
    with a.BudgetSession(a.lib.LEDGER,'analysis',300,'offline-diagnostics: independent verification and report calculations'),a.threadpool_limits(limits=1):
        r,bench=run()
    report(r,bench)
    a.write(a.OUT/'BUDGET_final.json',a.summary(a.lib.LEDGER))
    print(json.dumps({'verified':True,'budget':a.summary(a.lib.LEDGER)}))
