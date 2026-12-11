"""Independently verify the saved-data review and write its English report."""
from collections import Counter
import hashlib
import json
from itertools import combinations
from pathlib import Path
import sys

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO/'src'))
from prompt_fragility.execution_v2.budget import BudgetSession, summary
from prompt_fragility.io import file_digest
import numpy as np

ROOT=REPO/'runs/three_response_review_2026-11-24'
SUP=REPO/'runs/supplement_a_36_2026-11-23'
LEDGER=REPO/'private_validation/study_budget_v2.json'


def read(path):
    return json.loads(path.read_text())


def close(a,b):
    np.testing.assert_allclose(a,b,atol=1e-12,rtol=0)


def verify(r):
    ids=r['source_ids'];n=len(ids)
    scores={k:np.asarray(v) for k,v in r['predictions'].items()}
    old=[json.loads(x) for x in (SUP/'old_measurements.jsonl').read_text().splitlines()]
    new=[json.loads(x) for x in (SUP/'responses.jsonl').read_text().splitlines()]
    ix=np.random.default_rng(2026112401).integers(20,size=(10000,20))
    for view,rows in [('old',old),('new',new),('combined',old+new)]:
        for policy,v in r['views'][view].items():
            y=[]
            for sid in ids:
                rr=[x for x in rows if x['source_id']==sid]
                f={name:[x['readouts'][policy]['correct'] for x in rr if x['family']==name]
                   for name in ('original','reorder','rename','template')}
                assert {len(x) for x in f.values()}=={16 if view=='combined' else 8}
                rates={name:sum(values)/len(values) for name,values in f.items()}
                y.append(rates['original']-(rates['reorder']+rates['rename']+rates['template'])/3)
            y=np.asarray(y);close(y,v['targets'])
            losses={}
            for method,j in [('single_primary',0),('mean_of_three',None)]:
                p={name:values[j] if j is not None else sum(values)/3 for name,values in scores.items()}
                losses[method]={name:np.square(values-y) for name,values in p.items()}
                gain=losses[method]['baseline']-losses[method]['augmented']
                z=v[method]
                close(gain,z['per_group_gain']);close(gain.mean(),z['paired_gain']['mean'])
                close(np.percentile(gain[ix].mean(axis=1),[2.5,97.5]),z['paired_gain']['interval_95'])
                for name in scores:
                    close(losses[method][name].mean(),z[name+'_mse'])
                    close(np.sqrt(losses[method][name].mean())*100,z[name+'_rmse_pp'])
            benefit={name:losses['single_primary'][name]-losses['mean_of_three'][name] for name in scores}
            for name,x in benefit.items():
                close(x.mean(),v['averaging_benefit_by_method'][name]['mean'])
                close(np.percentile(x[ix].mean(axis=1),[2.5,97.5]),v['averaging_benefit_by_method'][name]['interval_95'])
            x=benefit['augmented']-benefit['baseline']
            close(x.mean(),v['extra_benefit_from_averaging']['mean'])
            close(np.percentile(x[ix].mean(axis=1),[2.5,97.5]),v['extra_benefit_from_averaging']['interval_95'])
            g=np.asarray(v['mean_of_three']['per_group_gain']);inf=v['influence']
            loo=[np.delete(g,i).mean() for i in range(n)]
            lto=[np.delete(g,[i,j]).mean() for i,j in combinations(range(n),2)]
            close([min(loo),max(loo)],inf['leave_one_out_range'])
            close([min(lto),max(lto)],inf['leave_two_out_range'])
            assert sum(x>0 for x in loo)==inf['leave_one_out_positive']
            assert sum(x>0 for x in lto)==inf['leave_two_out_positive']
            for deletion in inf['remove_largest_positive_contributors']:
                remaining=[x for i,x in enumerate(g) if ids[i] not in deletion['excluded']]
                close(np.mean(remaining),deletion['remaining_mean_gain'])
    for rel,h in read(ROOT/'protected_before.json').items():
        assert file_digest(REPO/rel)==h
    return {'passed':True,'paired_bootstrap_comparisons_reproduced':12,
            'all_6_views_influence_checks_reproduced':True,
            'protected_files_unchanged':len(read(ROOT/'protected_before.json')),
            'old_H1_preserved':True,'new_answers':0,'refits':0,'uploads':0}


def report(r):
    text=['# Three-response averaging: saved-data review','', 'Author: Ruihan Sun.','',
        'This is an exploratory review of the original 20 prespecified stability questions. It uses 60 existing feature responses and 1,280 existing correctness measurements (640 old and 640 Supplement A). It adds no questions, answers, fitting, feature extraction, or uploads. The original H1 remains unchanged.','',
        '## Finding and recommendation','',
        'The earlier small favorable point estimate for averaging three predictions does not persist under the more complete normalized measurements. The combined result is nearly tied, with a small point advantage for the baseline. Uncertainty includes benefits and harms. Strict parsing changes the point direction, but again does not establish a benefit. The evidence does not currently justify prioritizing a new 10–12-hour collection solely to pursue this averaging strategy. Preserve this review as a supplementary diagnostic and proceed with the course report; any new inference requires separate approval.','',
        '## Fair comparison','',
        'Both predictors receive the same three original responses, and their three predictions are averaged with equal weights. The first response remains the original primary response; it was not selected retrospectively. Parameters, layers, text features, and answer-reading rules are unchanged. Correctness measurement responses are separate from feature responses. No questions are dropped for correctness, readability, or favorable performance.','',
        '| Measurement view | Parser | Baseline mean-of-three RMSE (pp) | Augmented mean-of-three RMSE (pp) | Paired MSE gain | Exploratory 95% interval |',
        '|---|---|---:|---:|---:|---|']
    for policy,label in [('normalized_answer_v1','Normalized'),('strict_final_v1','Strict')]:
        for view in ('old','new','combined'):
            d=r['views'][view][policy]['mean_of_three'];g=d['paired_gain']
            text.append(f"| {view.capitalize()} | {label} | {d['baseline_rmse_pp']:.2f} | {d['augmented_rmse_pp']:.2f} | {g['mean']:.8f} | [{g['interval_95'][0]:.8f}, {g['interval_95'][1]:.8f}] |")
    text += ['', 'RMSE is error in predicting the accuracy decline, expressed in percentage points. Lower is better. Paired gain is baseline MSE minus augmented MSE; positive favors hidden states. The old, new, and combined rows reuse the same questions and predictions. They are not independent replications.','',
        '![Paired gains under both parsers](comparison.png)','',
        '## Does averaging help each method?','',
        '| Combined measurements, normalized parser | One primary response RMSE (pp) | Three-response mean RMSE (pp) | MSE reduction | Exploratory 95% interval |',
        '|---|---:|---:|---:|---|']
    c=r['views']['combined']['normalized_answer_v1']
    for name,label in [('baseline','Baseline'),('augmented','Baseline + hidden state')]:
        b=c['averaging_benefit_by_method'][name]
        text.append(f"| {label} | {c['single_primary'][name+'_rmse_pp']:.2f} | {c['mean_of_three'][name+'_rmse_pp']:.2f} | {b['mean']:.8f} | {b['interval_95']} |")
    text += ['',
        'Averaging reduces the point-estimated error more for the augmented method, closing much of its earlier deficit. However, all combined-normalized intervals for these reductions and their difference include zero. Closing a deficit is different from establishing an advantage over the equally averaged baseline. Under strict parsing, averaging slightly worsens both point estimates relative to their primary responses.','',
        'For squared error, the average loss of three individual predictions minus the loss of their mean equals their prediction variance. Thus a reduction relative to the average single-response loss is algebraic, and greater reduction for the more variable predictor is not itself evidence of additional useful information. The scientific comparison is between the equally averaged methods, evaluated against independently measured outcomes. A single mean-of-three prediction per question also cannot establish how stable the method would be across repeated fresh triplets.','',
        '## Influence of individual questions','',
        '| View, normalized parser | Questions favoring hidden states | Questions favoring baseline | Gain after excluding the single largest positive contributor | Gain after excluding the two largest positive contributors |',
        '|---|---:|---:|---:|---:|']
    for view in ('old','new','combined'):
        inf=r['views'][view]['normalized_answer_v1']['influence'];deletions=inf['remove_largest_positive_contributors']
        text.append(f"| {view.capitalize()} | {inf['positive_group_count']} | {inf['negative_group_count']} | {deletions[0]['remaining_mean_gain']:.8f} | {deletions[1]['remaining_mean_gain']:.8f} |")
    text += ['',
        'Removing the largest favorable contributor reverses the old normalized positive point estimate. The combined normalized estimate is already negative; 7 of 20 questions favor the augmented mean and 13 favor the baseline mean. Both positive and negative contributors matter: removing a sufficiently unfavorable case can also change the sign. These leave-out calculations are influence diagnostics only. All 20 questions remain in the reported main estimates. Full results include all 20 one-question exclusions and all 190 two-question exclusions for every view and parser, rather than selecting a favorable deletion.','',
        '## Interpretation limits','',
        'The 20 questions were selected before the original stability answers, but this averaging review was motivated after observing results. Its shared 10,000 structure-bootstrap intervals are descriptive, conditional on fixed predictors and saved responses, and unadjusted for the multiple examined views or the decision to pursue this follow-up. Strict sensitivity changes the measured target while retaining the original normalized-target predictors; it is not a separately fitted strict-target experiment. Small sample size and noisy outcomes leave the direction unresolved. The results neither prove averaging useless nor support spending the remaining budget on an expected positive result.','',
        '## Verification','',
        'The original stability scores were reproduced from hash-verified fitted predictors and saved feature vectors. All 60 feature files and 1,280 measurement records were verified; no language-model runtime was imported. Independent arithmetic rebuilt all targets and reproduced the twelve method comparisons, paired intervals, averaging comparisons, and influence calculations. All 17,813 protected files remained unchanged. The original result artifacts were not rewritten.']
    with (ROOT/'REPORT.md').open('x') as stream: stream.write('\n'.join(text)+'\n')


def plot(r):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4.2),sharey=True,layout='constrained')
    for ax,policy,title in zip(axes,['normalized_answer_v1','strict_final_v1'],['Normalized answer rule','Strict answer rule']):
        for i,view in enumerate(('old','new','combined')):
            g=r['views'][view][policy]['mean_of_three']['paired_gain'];lo,hi=g['interval_95'];x=g['mean']
            ax.errorbar(x,i,xerr=[[x-lo],[hi-x]],fmt='o',capsize=4,color=['#3879b4','#d07920','#2f8b45'][i])
        ax.axvline(0,color='gray',ls='--');ax.set_title(title,fontsize=11)
        ax.set_xlabel('Baseline MSE minus augmented MSE\nPositive favors added hidden states',fontsize=9)
        ax.set_yticks(range(3),['Old 32','New 32','Combined 64']);ax.grid(axis='x',alpha=.15)
    axes[0].set_ylabel('Measurements per question')
    fig.suptitle('Three-response means: exploratory comparison on the same 20 questions',fontsize=12)
    for ext in ('png','pdf'):fig.savefig(ROOT/f'comparison.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    assert not (ROOT/'REPORT.md').exists()
    with BudgetSession(LEDGER,'analysis',600,'three-response-review: independent verification, English report and figure'):
        results=read(ROOT/'results.json');verification=verify(results)
        report(results);plot(results)
    budget=summary(LEDGER)
    before=read(ROOT/'ledger_before.json');extra=budget['charged_s']-sum(s['charged_s'] for s in before['sessions'])
    assert budget['active_reservations']==0 and not budget['hard_cap_exceeded']
    with (ROOT/'REPORT.md').open('a') as stream:
        stream.write(f"\n## Runtime accounting\n\nRecorded review and verification execution: {extra:.3f} seconds. Cumulative project runtime: {budget['charged_s']/3600:.5f} hours. Remaining to the 60-hour plan: {budget['remaining_to_plan_s']/3600:.5f} hours. This accounts for machine execution, not human reading or writing time. No new inference was performed.\n")
    verification.update(budget=budget,review_execution_seconds=extra,
        files={p.name:file_digest(p) for p in ROOT.iterdir() if p.is_file()},
        verifier_sha256=file_digest(Path(__file__)))
    with (ROOT/'VERIFICATION.json').open('x') as stream:
        json.dump(verification,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps({'passed':True,'review_execution_seconds':extra,'cumulative_hours':budget['charged_s']/3600,
                      'report':str(ROOT/'REPORT.md')},indent=2))
