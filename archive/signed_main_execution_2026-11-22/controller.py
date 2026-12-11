"""Finite local execution of the already approved main and stability schedules."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from prompt_fragility.io import read_json, write_json, file_digest
from prompt_fragility.execution_v2.budget import BudgetSession, bounded_child, summary

REPO=Path(__file__).resolve().parents[2]
LOCAL=Path(__file__).resolve().parent
RUN=REPO/'runs/signed_main_120_2026-11-22'
LEDGER=REPO/'private_validation/study_budget_v2.json'
PYTHON=sys.executable
HASH='55e08331bd3a5428b20f8924ab29e8b68a0dbe7d854221da0df28b410a33612c'


def driver():
    spec=importlib.util.spec_from_file_location('signed_controller_driver',REPO/'scripts/run_signed_main.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def update(stage, **details):
    value={'stage':stage,'controller_pid':os.getpid(),'updated_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
           'package_hash':HASH,'uploads':0,**details}
    write_json(RUN/'LIVE_STATUS.json',value)
    print(json.dumps(value,allow_nan=False),flush=True)
    return value


def require_not_stopped():
    if (RUN/'STOP_REQUESTED').exists():
        raise RuntimeError('Explicit stop file is present; no new session will start')


def wait_existing(session_id):
    if not session_id:return
    update('waiting_for_initial_main_session',accounting_session=session_id)
    while True:
        require_not_stopped()
        matches=[s for s in read_json(LEDGER)['sessions'] if s.get('session_id')==session_id]
        if len(matches)!=1:raise ValueError('Initial accounting session identity changed')
        row=matches[0]
        if row['status']=='finished':
            if row.get('outcome')=='failed':raise RuntimeError('Initial main session failed; inspect its preserved log')
            return
        try:os.kill(row['pid'],0)
        except ProcessLookupError:raise RuntimeError('Unclosed reservation for a missing process; reconciliation required')
        time.sleep(10)


def environment(analysis=False):
    env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',
             PYTHONDONTWRITEBYTECODE='1',PYTORCH_ENABLE_MPS_FALLBACK='0',PYTORCH_MPS_FAST_MATH='0')
    if analysis:env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    return env


def collect_all(kind):
    d=driver();total=3960 if kind=='main' else 40
    for _ in range(100):
        require_not_stopped()
        package,config,schedule=d.inputs(RUN,kind)
        rows=d.validated_rows(d.response_root(RUN,kind),schedule,config)
        count=len(rows)
        if count==total:
            update(kind+'_collection_complete',saved_answers=count,budget=summary(LEDGER));return
        if kind=='main':
            forecast=d.resource_forecast(RUN,config,schedule,rows)
            if not forecast['within_hard_cap']:
                update('stopped_for_resource_review',kind=kind,saved_answers=count,forecast=forecast)
                return False
        index=len(list(RUN.glob(kind+'_session_*.log')))+1
        log=RUN/f'{kind}_session_{index:03d}.log'
        update(kind+'_collecting',saved_answers=count,target_answers=total,session_log=log.name,budget=summary(LEDGER))
        command=[PYTHON,'-B',str(REPO/'scripts/run_signed_main.py'),'run','--root',str(RUN),
                 '--kind',kind,'--through',str(total),'--session-seconds','3600','--approved','--package-hash',HASH]
        with log.open('x') as stream:
            result=subprocess.run(command,cwd=REPO,env=environment(),stdout=stream,stderr=subprocess.STDOUT)
        if result.returncode:raise RuntimeError(f'{kind} worker failed; preserve and inspect {log.name}')
        after=d.validated_rows(d.response_root(RUN,kind),schedule,config)
        if len(after)<=count:
            update('stopped_without_progress',kind=kind,saved_answers=len(after),session_log=log.name,budget=summary(LEDGER))
            return False
    raise RuntimeError('Fixed finite session safety limit reached')


def analysis_job(stage):
    require_not_stopped()
    available=summary(LEDGER)
    request=min(available['scope_remaining_s']['analysis'],available['remaining_to_hard_cap_s']-
                (available['scope_remaining_s']['stability'] if stage=='freeze' else 0))
    if request<240:raise RuntimeError('Insufficient analysis time; no extra allowance is authorized')
    checks=read_json(LOCAL/'PROGRAM_CHECKS.json')
    if not checks['passed'] or checks['analysis_code_sha256']!=file_digest(LOCAL/'analysis_workflow.py'):
        raise ValueError('Analysis implementation no longer matches checked code')
    update('analysis_'+stage,budget=available)
    index=len(list(RUN.glob('analysis_'+stage+'_*.log')))+1
    log=RUN/f'analysis_{stage}_{index:03d}.log'
    # The wrapper below keeps output in a local log while the existing watchdog
    # enforces the analysis allowance for the complete child process group.
    command=[PYTHON,'-B',str(LOCAL/'analysis_workflow.py'),stage,'--root',str(RUN)]
    with BudgetSession(LEDGER,'analysis',request,'signed-main-analysis: '+stage) as session:
        with log.open('x') as stream:
            child=subprocess.Popen(command,cwd=REPO,env=environment(True),stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            try:child.wait(timeout=max(1,session.allowance-30))
            except subprocess.TimeoutExpired:
                import signal
                os.killpg(child.pid,signal.SIGTERM)
                try:child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=5)
                raise RuntimeError('Analysis allowance exhausted; unfinished artifacts preserved')
            if child.returncode:raise RuntimeError(f'Analysis {stage} failed; inspect {log.name}')


def finalize():
    d=driver();package,config,schedule=d.inputs(RUN)
    rows=d.validated_rows(RUN,schedule,config)
    _,_,extra_schedule=d.inputs(RUN,'stability')
    extras=d.validated_rows(RUN/'stability',extra_schedule,config)
    if len(rows)!=3960 or len(extras)!=40:raise ValueError('Incomplete approved study')
    results=read_json(RUN/'analysis/results.json')
    protected=read_json(REPO/'private_validation/main_preparation_2026-11-22/protected_before.json')
    history=read_json(RUN/'execution_ledger_before.json')['sessions']
    with BudgetSession(LEDGER,'analysis',120,'signed-main-analysis: final integrity verification and reporting'):
        d.verify_files(REPO,protected)
        if read_json(LEDGER)['sessions'][:len(history)]!=history:raise ValueError('Old accounting sessions changed')
        if (results['main_responses_sha256']!=file_digest(RUN/'responses.jsonl') or
                results['stability_responses_sha256']!=file_digest(RUN/'stability/responses.jsonl')):
            raise ValueError('Final response files changed')
    budget=summary(LEDGER)
    h1=results['H1'];h2=results['H2_joint'];stability=results['stability']
    interpretation={'supports_H1':'Supports an incremental predictive benefit in this tested setting.',
        'inconclusive':'Inconclusive: the interval includes zero; this study cannot establish an incremental benefit.',
        'no_supported_improvement':'No supported improvement in this tested setting; the entire interval is at or below zero.'}[h1['interpretation']]
    lines=['# Main-study results','', 'Author: Ruihan Sun.','',
        'Completed local study: 120 independent structures, 3,960 primary answers and 40 prespecified stability answers. No files were uploaded.','',
        '## Primary H1 result','',interpretation,'',
        f"Validation-selected baseline: `{results['selection']['H1']['selected_baseline']}`. Selected correction: `{results['selection']['H1']['correction_spec']}`.",'',
        '| Metric | Result |','|---|---:|',
        f"| Baseline held-out MSE | {h1['baseline_mse']:.8f} |",
        f"| Baseline plus hidden-state MSE | {h1['augmented_mse']:.8f} |",
        f"| Paired absolute MSE improvement | {h1['paired_mse_improvement']:.8f} |",
        f"| 95% structure-bootstrap interval | [{h1['interval_95'][0]:.8f}, {h1['interval_95'][1]:.8f}] |",
        '| Independent test structures | 36 |','',
        'The target remains signed mean accuracy degradation over three equally weighted families. All cases, including wrong or invalid primary feature responses, are retained. Test labels did not select methods. The 0.5 measurement reference is diagnostic and did not filter questions or stop H1.','',
        '![Paired improvement](analysis/figures/paired_improvement.png)','',
        '## Measurement and family diagnostics','',
        f"Combined measurement-noise ratio over all 120 structures: {results['measurement']['H1_measurement_diagnostic']['ratio']}. Its uncertainty is reported in analysis/results.json. This ratio is not accuracy or a hypothesis test.",'',
        '| Family | Mean decline, all 120 (percentage points) | Mean decline, test 36 (percentage points) |',
        '|---|---:|---:|']
    for family,values in results['family_effect'].items():
        lines.append(f"| {family} | {100*values['mean_decline']:.2f} | {100*values['test_mean_decline']:.2f} |")
    lines += ['',f"Opposite estimated family directions occur in {results['opposing_family_direction_groups']}/120 structures. Per-question largest estimated family decline, A/B disagreement and all family ratios are retained. A noisy maximum does not identify a reliably worst family.",'',
        '## Exploratory H2 and stability','',
        f"H2 average paired MSE improvement across three held-out-family experiments: {h2['mean_paired_mse_improvement']:.8f}, 95% shared-group interval [{h2['interval_95'][0]:.8f}, {h2['interval_95'][1]:.8f}]. All three family outcomes are reported; this is exploratory.",'',
        f"Stability: {stability['groups']} preselected held-out structures, three independent original responses each. Parameters and model selection were frozen before the 40 additional answers. {stability['same_readable_label_groups']} structures had the same readable YES/NO label across all three responses. Prediction ranges and ranking agreement are in analysis/results.json.",'',
        '![Stability](analysis/figures/prediction_stability.png)','',
        '## Answer quality and interpretation','',
        '| Records | Answers | Readable | Correct | Readable wrong | Truncated | Other unreadable |','|---|---:|---:|---:|---:|---:|---:|']
    for name,c in results['answer_counts'].items():
        lines.append(f"| {name} | {c['answers']} | {c['readable']} | {c['correct']} | {c['readable_wrong']} | {c['truncated']} | {c['other_unreadable']} |")
    lines += ['', 'Strict and normalized parsing, input difficulty, primary-response readability/correctness subgroups, and the one training-label permutation control are included in the machine-readable results. Subgroups are descriptive; a single shuffled control is not a permutation p-value. No response was replaced to improve the result.','',
        '## Runtime and preservation','',f"Cumulative restored-study runtime: {budget['charged_s']/3600:.4f} hours. Plan: 60 hours; hard maximum: 65 hours. All previously charged time is retained. Current unclosed reservations: {budget['active_reservations']}.",'',
        f"All {len(protected):,} protected earlier files and all {len(history)} preceding accounting sessions are unchanged. Scientific responses, seeds, features, strict/normalized scores, model revision, configuration hashes and frozen predictions are preserved.",'',
        '## Limits','', *['- '+text for text in results['limitations']], '',
        'The result concerns incremental prediction under this measured protocol; it does not establish a causal mechanism or broad robustness improvement. Publication potential requires a separate assessment and additional external validation.','']
    (RUN/'REPORT.md').write_text('\n'.join(lines))
    state=read_json(REPO/'private_validation/STATE.json')
    state['current_stage']='signed_main_complete_results_ready'
    state['signed_main_execution'].update(status='complete',main_answers=3960,stability_answers=40,
        H1_tested=True,H2_tested=True,H1_interpretation=h1['interpretation'],report=str((RUN/'REPORT.md').relative_to(REPO)),
        main_inference_authorized=False,stability_inference_authorized=False,uploads=0)
    state['main_machine_time_allowance'].update(charged_hours=budget['charged_s']/3600,
        remaining_to_plan_hours=budget['remaining_to_plan_s']/3600,remaining_to_hard_cap_hours=budget['remaining_to_hard_cap_s']/3600)
    write_json(REPO/'private_validation/STATE.json',state)
    integrity={'passed':True,'package_hash':HASH,'main_answers':3960,'stability_answers':40,
        'protected_prior_files_unchanged':len(protected),'prior_accounting_sessions_preserved':len(history),
        'budget':budget,'H1_tested':True,'H2_tested':True,'uploads':0,
        'main_responses_sha256':file_digest(RUN/'responses.jsonl'),'stability_responses_sha256':file_digest(RUN/'stability/responses.jsonl')}
    write_json(RUN/'FINAL_INTEGRITY.json',integrity)
    update('complete',H1_interpretation=h1['interpretation'],paired_mse_improvement=h1['paired_mse_improvement'],interval_95=h1['interval_95'],budget=budget)


def main(existing=None):
    if (RUN/'FINAL_INTEGRITY.json').exists():
        print('Already completed; preserve existing results.');return
    wait_existing(existing)
    if collect_all('main') is False:return
    if not (RUN/'analysis/predictions_frozen.json').exists():analysis_job('freeze')
    if collect_all('stability') is False:return
    if not (RUN/'analysis/results.json').exists():analysis_job('evaluate')
    finalize()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--existing-session')
    args=parser.parse_args()
    try:main(args.existing_session)
    except BaseException as exc:
        update('stopped_for_review',error=type(exc).__name__+': '+str(exc),budget=summary(LEDGER))
        traceback.print_exc();sys.exit(1)
