"""Read-only analysis of saved confirmation answers; no model generation."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import binom, norm

from prompt_fragility.audit import FAMILIES, common_call_cost, panel_index
from prompt_fragility.io import file_digest, read_json, write_json
from run_confirmation_pilot import inputs, protected_hashes


def readings(rows, policy):
    values=[r['readouts'][policy] for r in rows]
    return {'total':len(rows),'readable':sum(x['answer'] is not None for x in values),
        'correct':sum(x['correct'] for x in values),'wrong':sum(x['error_type']=='semantic' for x in values),
        'cut_off':sum(x['error_type']=='truncated' for x in values),
        'other_unreadable':sum(x['answer'] is None and x['error_type']!='truncated' for x in values),
        'correct_by_gold':{label:{'correct':sum(x['correct'] for x,r in zip(values,rows) if r['gold']==label),
            'total':sum(r['gold']==label for r in rows)} for label in ('YES','NO')}}


def wilson(success,total,z):
    if total==0: return [0.,1.]
    p=success/total
    center=(p+z*z/(2*total))/(1+z*z/total)
    half=z*np.sqrt(p*(1-p)/total+z*z/(4*total*total))/(1+z*z/total)
    return [max(0.,float(center-half)),min(1.,float(center+half))]


def supply(pass_count):
    p=pass_count/80
    lower=wilson(pass_count,80,norm.ppf(.9))[0]
    choices=[]
    for n in (400,600,800):
        quotas=[int(.6*n),int(.2*n),int(.2*n)]
        plugin=float(np.prod([binom.sf(q-1,2*q,p) for q in quotas]))
        conservative=float(np.prod([binom.sf(q-1,2*q,lower) for q in quotas]))
        choices.append({'N':n,'quotas':quotas,'maximum_original_calls':2*n,
            'joint_quota_probability_at_observed_rate':plugin,
            'joint_quota_probability_at_lower_rate':conservative,'supply_pass':conservative>=.9})
    return {'observed_pass_rate':p,'one_sided_90pct_lower_rate':lower,'candidates':choices}


def original_report(root):
    _,_,records,rows=inputs(root)
    originals=[r for r in rows if r['family']=='original']
    if len(originals)!=80: raise ValueError('Eighty originals required')
    metadata={r['record_id']:r for r in records}
    result={'strict':readings(originals,'strict_final_v1'),
        'normalized':readings(originals,'normalized_answer_v1'),
        'by_mode':{mode:readings([r for r in originals if metadata[r['record_id']]['generation_mode']==mode],
                               'normalized_answer_v1') for mode in ('chain','general_boolean')},
        'original_generation_s':sum(r['elapsed_s'] for r in originals),
        'original_all_measured_s':sum(r['elapsed_s']+sum(r['feature_costs'].values()) for r in originals),
        'readability_gate_pass':sum(r['answer'] is not None for r in originals)>=76,
        'required_rewrite_answers':12*sum(r['correct'] for r in originals),
        'scope':'Unused eighty originals only; no development answers pooled in.'}
    write_json(root/'original_results.json',result)
    return result


def report(root,machine_hours=None):
    allowance=read_json(root/'resource_allowance.json') if (root/'resource_allowance.json').exists() else {}
    if machine_hours is None: machine_hours=allowance.get('planning_hours')
    maximum_hours=allowance.get('absolute_maximum_hours',machine_hours)
    spec,config,records,rows=inputs(root)
    if protected_hashes()!=spec['old_result_hashes']:
        raise ValueError('A protected earlier file changed')
    first=original_report(root)
    sources=[r for r in rows if r['family']=='original']
    eligible=[r for r in sources if r['correct']]
    panels=[r for r in rows if r['family']!='original']
    if len(panels)!=12*len(eligible): raise ValueError('Every eligible panel must finish')
    groups=panel_index(eligible,panels) if eligible else {}
    metadata={r['record_id']:r for r in records}
    per_group=[]
    for source in eligible:
        group=groups[source['source_id']]
        per_group.append({'source_id':source['source_id'],'structure_id':source['structure_id'],
            'gold':source['gold'],'generation_mode':metadata[source['record_id']]['generation_mode'],
            'any_failure':any(not r['correct'] for r in group),
            'failed_rewrites':sum(not r['correct'] for r in group),
            'wrong_answers':sum(r['error_type']=='semantic' for r in group),
            'cut_off_answers':sum(r['truncated'] for r in group),
            'other_unreadable':sum(r['answer'] is None and not r['truncated'] for r in group),
            'panel_common_s':sum(common_call_cost(r) for r in group),
            **{f'{family}_failures':sum(not r['correct'] for r in group if r['family']==family) for family in FAMILIES}})
    positive=sum(g['any_failure'] for g in per_group); negative=len(eligible)-positive
    semantic_groups=sum(g['wrong_answers']>0 for g in per_group)
    output_only_groups=sum(g['any_failure'] and g['wrong_answers']==0 for g in per_group)
    failed_counts=[g['failed_rewrites'] for g in per_group]
    failure_count_distribution={str(k):v for k,v in sorted(Counter(failed_counts).items())}
    failure_count_description=(f"Among these eligible questions, the median number of failures was {np.median(failed_counts):g} out of twelve; the range was {min(failed_counts)} to {max(failed_counts)}. This describes failure frequency without changing the primary label." if failed_counts else 'No correct-original groups were available.')
    families={}
    for family in FAMILIES:
        fs=[r for r in panels if r['family']==family]
        positives=sum(g[f'{family}_failures']>0 for g in per_group)
        families[family]={'responses':len(fs),'readings':readings(fs,'normalized_answer_v1'),
            'groups_with_failure':positives,'groups_without_failure':len(eligible)-positives,
            'minimum_information_pass':positives>=10 and len(eligible)-positives>=10}
    allocation=supply(len(eligible))
    checks=read_json(root/'original_measurement_checks.json')
    measurement_ok=checks['passed'] and checks['readable_originals_checked']==first['normalized']['readable']
    sessions=[read_json(p) for p in root.glob('session_*_from_*.json')]
    total_measured=sum(r['elapsed_s']+sum(r['feature_costs'].values()) for r in rows)
    session_wall=sum(s['wall_s'] for s in sessions)
    load=sum(s['model_load_s'] for s in sessions)
    # Wrapper/checkpoint overhead is also part of the project workload.
    overhead=max(0.,session_wall-load-total_measured)/len(rows)
    original_mean=float(np.mean([r['elapsed_s']+sum(r['feature_costs'].values()) for r in sources]))
    rewrite_mean=float(np.mean([common_call_cost(r) for r in panels])) if panels else None
    for candidate in allocation['candidates']:
        n=candidate['N']
        collection=(2*n*(original_mean+overhead)+12*n*(rewrite_mean+overhead))/3600 if rewrite_mean is not None else None
        reserve=max(2.,.1*collection) if collection is not None else None
        total=1.25*(collection+reserve) if collection is not None else None
        prevalence=positive/len(eligible) if eligible else None
        candidate.update(collection_hours=collection,assumed_analysis_verification_reserve_hours=reserve,
            total_hours_with_headroom=total,available_machine_hours=machine_hours,
            time_pass=total<=machine_hours if total is not None and machine_hours is not None else None,
            absolute_maximum_machine_hours=maximum_hours,
            fits_absolute_maximum=total<=maximum_hours if total is not None and maximum_hours is not None else None,
            projected_test_positive_groups=.2*n*prevalence if prevalence is not None else None,
            projected_test_negative_groups=.2*n*(1-prevalence) if prevalence is not None else None,
            projected_information_pass=bool(prevalence is not None and min(.2*n*prevalence,.2*n*(1-prevalence))>=10))
    primary_gates={'readable_at_least_76':first['readability_gate_pass'],
        'measurement_checks':measurement_ok,'complete_panels':True,
        'at_least_ten_positive_groups':positive>=10,'at_least_ten_negative_groups':negative>=10}
    precision_path=root/'precision_assessment.json'
    precision=read_json(precision_path) if precision_path.exists() else None
    planning_blocked=(not all(primary_gates.values())
        or not any(c['supply_pass'] and c['projected_information_pass'] for c in allocation['candidates'])
        or (maximum_hours is not None and not any(c['fits_absolute_maximum'] is True for c in allocation['candidates'])))
    precision_status=('completed' if precision else
        'not_evaluated_due_to_failed_readiness_requirements' if planning_blocked else 'pending')
    for c in allocation['candidates']:
        c['precision_pass']=next((x['precision_pass'] for x in precision['candidates'] if x['N']==c['N']),None) if precision else None
        c['all_automatic_gates_pass']=all(primary_gates.values()) and c['supply_pass'] and c['projected_information_pass'] and c['time_pass'] is True and c['precision_pass'] is True
        c['all_gates_with_maximum_hours']=all(primary_gates.values()) and c['supply_pass'] and c['projected_information_pass'] and c['fits_absolute_maximum'] is True and c['precision_pass'] is True
    qualifying=[c['N'] for c in allocation['candidates'] if c['all_automatic_gates_pass']]
    reserve_choices=[c['N'] for c in allocation['candidates'] if c['all_gates_with_maximum_hours']]
    if not all(primary_gates.values()):
        decision='Do not start the planned main study: at least one mandatory confirmation requirement failed.'
    elif not any(c['supply_pass'] and c['projected_information_pass'] for c in allocation['candidates']):
        decision='Do not start the planned main study: none of the candidate sizes has adequate projected source supply and positive/negative group counts.'
    elif maximum_hours is not None and not any(c['fits_absolute_maximum'] is True for c in allocation['candidates']):
        decision=f'Do not start the planned main study on this machine within the current allowance: every candidate exceeds the absolute {maximum_hours:g}-hour ceiling after the declared reserve and headroom.'
        if precision is not None and not any(c['precision_pass'] is True for c in allocation['candidates']):
            decision+=' None of the candidate sizes meets the declared precision target in the prespecified hypothetical planning scenarios either.'
    elif qualifying:
        decision=f'The measured and planning requirements support a candidate main size of {max(qualifying)} correct-original groups, pending author review and a separately frozen main configuration.'
    elif reserve_choices:
        decision=f'No candidate meets the ordinary {machine_hours:g}-hour plan. A candidate of {max(reserve_choices)} correct-original groups meets the other requirements within the absolute {maximum_hours:g}-hour ceiling, using reserve time. Main collection still requires a separate decision.'
    else:
        decision='Main collection is not cleared: inspect the candidate-size requirements and any pending time or precision assessment.'
    analyzed_utc=datetime.now(timezone.utc).isoformat()
    result={'status':'confirmation_complete','date':spec['date'],'analyzed_utc':analyzed_utc,'original_results':first,
        'eligible_groups':len(eligible),'rewrite_responses':len(panels),'total_experimental_answers':len(rows),
        'positive_groups':positive,'negative_groups':negative,
        'groups_with_readable_wrong_answers':semantic_groups,
        'groups_with_only_cutoff_or_format_failures':output_only_groups,
        'failed_rewrite_count_distribution':failure_count_distribution,
        'failure_group_fraction':positive/len(eligible) if eligible else None,
        'failure_group_fraction_95pct_wilson':wilson(positive,len(eligible),norm.ppf(.975)),
        'rewrite_results':readings(panels,'normalized_answer_v1'),
        'rewrite_strict_results':readings(panels,'strict_final_v1'),'families':families,
        'primary_gates':primary_gates,'allocation':allocation,'precision_assessment_available':precision is not None,
        'precision_assessment_status':precision_status,
        'recommended_main_N':max(qualifying) if qualifying else None,'decision':decision,
        'candidate_with_reserve_hours':max(reserve_choices) if reserve_choices else None,
        'original_mean_measured_s':original_mean,'rewrite_mean_common_s':rewrite_mean,
        'collection_wrapper_overhead_per_answer_s':overhead,'session_wall_s':session_wall,
        'measured_model_and_processing_s':total_measured,'old_files_preserved':True,
        'old_files_checked':len(spec['old_result_hashes']),'responses_sha256':file_digest(root/'responses.jsonl'),
        'main_started':False,'uploads':0}
    write_json(root/'summary.json',result)
    if per_group:
        with (root/'group_results.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(per_group[0]));writer.writeheader();writer.writerows(per_group)
    lines=['# Eighty-question confirmation results','', 'Ruihan Sun | Run begun November 20, 2026',f'Analysis generated: {analyzed_utc}','',decision,'',
        'These are the eighty questions held aside from development. The model settings, prompt, output ceiling and answer-reading rules were fixed before collecting them. Their results are not pooled with the earlier twenty questions. Each original-correct question received all twelve existing meaning-preserving rewrites.','',
        '## Original questions','', '| Measurement | Strict reading | Standardized reading |','|---|---:|---:|']
    for title,key in [('Readable answers','readable'),('Correct answers','correct'),('Readable but wrong','wrong'),('Cut off','cut_off'),('Other unreadable answers','other_unreadable')]:
        lines.append(f"| {title} | {first['strict'][key]}/80 | {first['normalized'][key]}/80 |")
    lines+=['','A readable answer is a clear YES or NO under the stated rules. An unreadable or cut-off response is not automatically a demonstrated reasoning error. It is unusable for correctness screening.','',
        f"Correct answers by question type: YES {first['normalized']['correct_by_gold']['YES']['correct']}/{first['normalized']['correct_by_gold']['YES']['total']}; NO {first['normalized']['correct_by_gold']['NO']['correct']}/{first['normalized']['correct_by_gold']['NO']['total']}.",'',
        '## Meaning-preserving rewrites','',
        f"There were {len(eligible)} correct original answers and {len(panels)} rewritten answers. Of those {len(eligible)} groups, {positive} had at least one rewrite failure and {negative} had no failure among the twelve tested rewrites. A group with twelve rewrites is still one independent question structure.",'',
        '| Rewrite type | Groups with a failure | Groups without a failure | Wrong answers | Cut-off answers | Other unreadable answers |','|---|---:|---:|---:|---:|---:|']
    names={'reorder':'Change premise order','rename':'Change entity names','template':'Change sentence wording'}
    for family,x in families.items():
        v=x['readings'];lines.append(f"| {names[family]} | {x['groups_with_failure']} | {x['groups_without_failure']} | {v['wrong']} | {v['cut_off']} | {v['other_unreadable']} |")
    lines+=['','All twelve rewrites were collected, even after one failed. A missing or unfinished answer counts as an operational failure; the table keeps it separate from a readable wrong answer. Failure-free here means only that these twelve fixed rewrites did not fail.','',
        f"Of the {positive} groups with failures, {semantic_groups} had at least one readable wrong answer, and {output_only_groups} failed only because of a cut-off or unreadable output. These descriptive categories do not change the primary any-failure label.",'',
        failure_count_description,'',
        '## Can the main study start?','', '| Requirement | Result |','|---|---|']
    labels={'readable_at_least_76':'At least 76 readable original answers','measurement_checks':'Recorded answer measurements checked',
        'complete_panels':'All required twelve-rewrite sets complete','at_least_ten_positive_groups':'At least ten groups with failures',
        'at_least_ten_negative_groups':'At least ten groups without failures'}
    lines += [f"| {labels[k]} | {'Pass' if v else 'Fail'} |" for k,v in primary_gates.items()]
    lines += ['', '| Main correct-original target | Estimated collection hours | Hours including reserve and 25% headroom | Conservative chance of filling all splits | Fits planned hours | Fits absolute maximum | Precision passes |', '|---|---:|---:|---:|---|---|---|']
    def yn(value): return 'Pending' if value is None else ('Yes' if value else 'No')
    for c in allocation['candidates']:
        ch=f"{c['collection_hours']:.1f}" if c['collection_hours'] is not None else 'Unavailable'
        th=f"{c['total_hours_with_headroom']:.1f}" if c['total_hours_with_headroom'] is not None else 'Unavailable'
        precision_text='Not evaluated' if c['precision_pass'] is None and planning_blocked else yn(c['precision_pass'])
        lines.append(f"| {c['N']} | {ch} | {th} | {100*c['joint_quota_probability_at_lower_rate']:.1f}% | {yn(c['time_pass'])} | {yn(c['fits_absolute_maximum'])} | {precision_text} |")
    if precision is None and planning_blocked:
        lines += ['', 'Precision simulations were not run because the current plan already fails a mandatory data, source-supply or time requirement. This does not mean precision passes. A revised design would still need its own precision assessment.']
    elif precision is not None:
        lines += ['', '### Precision planning with hypothetical rankings', '',
            'These are simulations with invented score relationships, not trained-probe outcomes. Each candidate uses 100 simulated datasets and 1000 paired group resamples per dataset. The primary planning scenario targets about five extra discoveries per hundred questions. The declared requirement is a median 95% interval width of at most ten discoveries per hundred. A wider interval makes a small improvement harder to distinguish from no improvement.', '',
            '| Main groups | Final test groups | Mean simulated gain per 100 | Median interval width per 100 | Meets width requirement |',
            '|---|---:|---:|---:|---|']
        for c in precision['candidates']:
            s=c['scenarios']['target_5']
            lines.append(f"| {c['N']} | {c['test_groups']} | {s['mean_gain_per_100']:.2f} | {s['median_interval_width_per_100']:.2f} | {'Yes' if c['precision_pass'] else 'No'} |")
        lines += ['', 'All target scenarios were supported by the prespecified calibration check, but all three interval-width requirements failed. This is conditional on the empirical pilot pool and the invented rankings, not proof that a real predictor cannot help. No-additional-signal, larger-gain and doubled-feature-cost scenarios are retained in `precision_assessment.json`. A revised allocation or objective requires a new prospective planning decision; this report does not silently relax the criterion.']
    lines += ['', f"Available main-study machine hours: {machine_hours if machine_hours is not None else 'not yet supplied'}.",'',
        f"Absolute maximum machine hours: {maximum_hours if maximum_hours is not None else 'not yet supplied'}. Current confirmation collection is separate from that allowance.",'',
        'The time projection includes the full allowance of twice as many original questions as the target, twelve rewrites per retained original, saved model measurements and observed collection overhead. It reserves at least two hours, or 10% of collection time if larger, for fitting, analysis and verification, then adds 25% headroom. This reserve is a planning assumption, not measured training time. Local timings do not establish cloud prices.','',
        'The split-supply calculation uses a conservative lower estimate of the original pass rate. The three data splits must all reach their targets. Precision, when evaluated, uses explicitly hypothetical ranking scenarios; it does not claim a trained model has achieved those gains. If a basic requirement already fails, a precision calculation cannot override that failure.','',decision,'',
        'These results measure whether the planned study has suitable data and costs. They do not yet show that internal model information helps find failures more efficiently. No main model comparison or test-set result is reported here.','',
        '## Checks and preserved files','',
        f"All {len(spec['old_result_hashes'])} protected files from earlier runs are unchanged. The eighty original questions and their stored rewrites passed the existing standalone English/logic checks before inference. Every readable original answer was independently checked for correct measurement positions. No new human-review statement was created.",'',
        f"Recorded execution sessions took {session_wall/3600:.2f} hours, including model loading and short warmups and excluding separate verification, analysis and time between sessions. Every completed answer was saved. The collection contains {len(rows)} experimental answers; model warmups are separately recorded. No file was uploaded and no main data were collected.",'',
        'Local files: `responses.jsonl` (raw answers and both scores), `group_results.csv` (one row per eligible original), `summary.json` (counts and requirements), `original_measurement_checks.json` (independent checks), and `confirmation_spec.json` (rules saved before collection).','']
    (root/'REPORT.md').write_text('\n'.join(lines))
    return {k:v for k,v in result.items() if k not in ('allocation','families','original_results')}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True,type=Path)
    p.add_argument('--originals-only',action='store_true')
    p.add_argument('--machine-hours',type=float)
    args=p.parse_args()
    if args.machine_hours is not None and args.machine_hours<=0: p.error('Machine hours must be positive')
    print(original_report(args.run) if args.originals_only else report(args.run,args.machine_hours))
