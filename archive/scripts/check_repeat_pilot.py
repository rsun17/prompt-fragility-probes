"""Twelve local repeated answers on four already observed questions only."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
from itertools import combinations
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

from prompt_fragility import inference
from prompt_fragility.generate import validate_manifest
from prompt_fragility.io import digest, file_digest, load_config, read_json, read_jsonl, write_json, write_jsonl
from prompt_fragility.paired_pilot import immutable_json, memory_snapshot, verify_direct
from prompt_fragility.validation import load_verified_manifest

BASELINE = Path('runs/mps_normalized_1024_2026-11-20')
BASE_RESPONSE_SHA = '40acbfb5b47fa4b0a767c07e0be43f5d244490e7ceb973ff6c8d3bb654070b50'
OLD_DIRECTORIES = [Path('runs/colab_pilot_2026-11-02'), Path('runs/mps_paired_2026-11-14'),
                   Path('runs/mps_bounded_2026-11-14'), BASELINE]
TAGS = ('fresh_a', 'fresh_b', 'resumed')
CASES = (1, 2, 3, 5)
ATOL = RTOL = 1e-3


def protected_hashes():
    return {str(p): file_digest(p) for folder in OLD_DIRECTORIES
            for p in sorted(folder.rglob('*')) if p.is_file()}


def code_files():
    return [Path(__file__), Path('tests/test_repeat_pilot.py')] + sorted(Path('src/prompt_fragility').glob('*.py'))


def code_hash():
    return digest({str(p.relative_to(Path.cwd())) if p.is_absolute() else str(p): file_digest(p)
                   for p in code_files()})


def baseline():
    if file_digest(BASELINE / 'responses.jsonl') != BASE_RESPONSE_SHA:
        raise ValueError('The prior twenty responses changed')
    config = load_config(BASELINE / 'config.json')
    spec = read_json(BASELINE / 'development_spec.json')
    records, _ = load_verified_manifest(BASELINE / 'manifest.jsonl', spec['manifest_sha256'])
    rows = inference.validate_saved_responses(config, records, BASELINE)
    if len(rows) != 20 or not read_json(BASELINE / 'summary.json')['development_pass']:
        raise ValueError('The prior twenty-question check must be complete and passed')
    # All inference and reading code must remain exactly as in the passing run.
    for p in Path('src/prompt_fragility').glob('*.py'):
        if file_digest(p) != file_digest(BASELINE / 'source_snapshot' / p):
            raise ValueError(f'Passing-run production code changed: {p}')
    selected = [rows[i-1] for i in CASES]
    expected = {r['record_id'] for label in ('YES', 'NO')
                for r in [x for x in rows if x['correct'] and x['gold'] == label][:2]}
    if {r['record_id'] for r in selected} != expected or not all(r['correct'] for r in selected):
        raise ValueError('Cases must be the declared first two correct answers for each label')
    return config, records, selected


def prepare(root):
    if any(root.resolve().is_relative_to(p.resolve()) for p in OLD_DIRECTORIES):
        raise ValueError('A new separate directory is required')
    base_config, all_records, selected = baseline()
    sources = [r['source_id'] for r in selected]
    records = [r for source in sources for r in all_records if r['source_id'] == source]
    validate_manifest(records)
    if len(records) != 52 or [r['source_id'] for r in records if r['family'] == 'original'] != sources:
        raise ValueError('Only four declared original groups may be prepared')
    meta = {}
    for tag in TAGS:
        config = deepcopy(base_config)
        config.pop('config_hash', None)
        config.pop('run_id', None)
        config['dataset']['candidates'] = 4
        config['pilot_development'].update(scope='Four fixed old originals, one answer each; no rewrites or unused questions',
            repeat_tag=tag, repeat_cases=list(CASES), repeat_sources=sources,
            baseline_response_sha256=BASE_RESPONSE_SHA)
        config['config_hash'] = digest(config)
        immutable_json(root / tag / 'config.json', config)
        path = root / tag / 'manifest.jsonl'
        if path.exists():
            if read_jsonl(path) != records:
                raise ValueError('Prepared question file changed')
        else:
            write_jsonl(path, records)
        meta[tag] = {'config_hash': config['config_hash'], 'manifest_sha256': file_digest(path)}
    spec = {'date': '2026-11-20', 'baseline': str(BASELINE), 'baseline_response_sha256': BASE_RESPONSE_SHA,
        'cases': list(CASES), 'source_ids': sources, 'record_ids': [r['record_id'] for r in selected],
        'runs': meta, 'code_hash': code_hash(), 'old_result_hashes': protected_hashes(),
        'atol': ATOL, 'rtol': RTOL, 'experimental_answers': 12,
        'stages': [{'tag': 'fresh_a', 'total': 4}, {'tag': 'fresh_b', 'total': 4},
                   {'tag': 'resumed', 'total': 2}, {'tag': 'resumed', 'total': 4}],
        'exact_requirements': ['full response text', 'generated text-piece IDs', 'answer and correctness',
                               'strict and standardized readings', 'answer positions', 'termination'],
        'numeric_requirements': 'All prompt/answer feature arrays, saved confidence values and independently recalculated YES/NO scores must be finite and pass the fixed absolute/relative tolerances in every pair of runs, including the prior baseline.',
        'score_scope': 'The two raw YES/NO scores are recalculated from saved text without generating new answers. Saved generation confidence and answer log probability are also compared. Full-vocabulary generation scores were not retained.',
        'pause_scope': 'Stop after two fully saved responses; exit the process, reopen, preserve the saved prefix and finish the remaining two.',
        'warmup_scope': 'One short two-token warmup per new execution process, separately recorded; not a repeat of a study question.',
        'confirmation_authorized': False, 'uploads_authorized': False}
    immutable_json(root / 'repeat_spec.json', spec)
    for p in code_files():
        rel = p.relative_to(Path.cwd()) if p.is_absolute() else p
        target = root / 'source_snapshot' / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if file_digest(target) != file_digest(p):
                raise ValueError('Saved code copy changed')
        else:
            shutil.copyfile(p, target)
    return {'prepared': True, 'cases': list(CASES), 'experimental_answers': 12}


def inputs(root, tag):
    if tag not in TAGS:
        raise ValueError('Unknown repeat run')
    spec = read_json(root / 'repeat_spec.json')
    if code_hash() != spec['code_hash']:
        raise ValueError('The frozen repeat-check code changed')
    config = load_config(root / tag / 'config.json')
    if config['config_hash'] != spec['runs'][tag]['config_hash']:
        raise ValueError('Repeat settings changed')
    records, _ = load_verified_manifest(root / tag / 'manifest.jsonl', spec['runs'][tag]['manifest_sha256'])
    if [r['record_id'] for r in records if r['family'] == 'original'] != spec['record_ids']:
        raise ValueError('The four questions or their order changed')
    rows = (inference.validate_saved_responses(config, records, root / tag)
            if (root / tag / 'runtime.json').exists() else [])
    if [r['record_id'] for r in rows] != spec['record_ids'][:len(rows)] or len(rows) > 4:
        raise ValueError('Unexpected response order or count')
    if any(r['family'] != 'original' for r in rows):
        raise ValueError('Rewritten questions are outside this check')
    return spec, config, records, rows


def verify_pause_prefix(folder, receipt):
    payload = (folder / 'responses.jsonl').read_bytes()
    if len(payload) < receipt['prefix_bytes'] or hashlib.sha256(
            payload[:receipt['prefix_bytes']]).hexdigest() != receipt['prefix_sha256']:
        raise ValueError('The saved two-answer prefix changed')
    for name, sha in receipt['feature_hashes'].items():
        if file_digest(folder / name) != sha:
            raise ValueError('A saved pre-stop feature file changed')


def run(root, tag, total):
    if (tag != 'resumed' and total != 4) or (tag == 'resumed' and total not in (2, 4)):
        raise ValueError('Only two full runs and one two-plus-two run are allowed')
    spec, config, records, rows = inputs(root, tag)
    if len(rows) >= total:
        return {'status': 'already_complete', 'tag': tag, 'records': len(rows), 'new_answers': 0}
    folder = root / tag
    if tag == 'fresh_b' and len(inputs(root, 'fresh_a')[3]) != 4:
        raise ValueError('The first fresh run must finish first')
    if tag == 'resumed' and len(inputs(root, 'fresh_b')[3]) != 4:
        raise ValueError('Both fresh runs must finish before the stop/resume check')
    if tag == 'resumed' and total == 4:
        if len(rows) != 2:
            raise ValueError('Resume must start from exactly two saved answers')
        receipt = read_json(folder / 'pause_receipt.json')
        verify_pause_prefix(folder, receipt)
        if receipt['process_id'] == os.getpid():
            raise ValueError('Resume must reopen the program in a different process')
    elif rows:
        raise ValueError('Unexpected partial run; inspect before any unplanned recovery')
    import torch
    torch.manual_seed(config['inference']['seed'])
    np.random.seed(config['inference']['seed'])
    torch.use_deterministic_algorithms(config['inference']['deterministic_algorithms'])
    start = time.perf_counter()
    engine = inference._HFBackend(config)
    session = {'process_id': os.getpid(), 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'initial_responses': len(rows), 'target_responses': total, 'model_load_s': time.perf_counter()-start,
        'power': subprocess.check_output(['pmset', '-g', 'batt'], text=True),
        'memory_samples': [], 'initial_memory': memory_snapshot(torch)}
    session_path = folder / f'session_from_{len(rows):02d}.json'
    if session_path.exists():
        raise ValueError('Session record already exists; do not overwrite a prior attempt')
    write_json(session_path, session)
    for i in range(len(rows), total):
        result = inference.run_inference(config, records, folder, max_records=1, originals_only=True,
                                         _shared_engine=engine)
        row = read_jsonl(folder / 'responses.jsonl')[-1]
        if result['new_records'] != 1 or row['record_id'] != spec['record_ids'][i]:
            raise ValueError('The four-question schedule changed')
        session['memory_samples'].append({'case': CASES[i], **memory_snapshot(torch)})
        session.update(completed_responses=i+1, wall_s=time.perf_counter()-start)
        write_json(session_path, session)
        print({'run': tag, 'original_case': CASES[i], 'answer': row['answer'], 'correct': row['correct'],
               'tokens': row['output_tokens'], 'generation_s': row['elapsed_s']}, flush=True)
    if tag == 'resumed' and total == 2:
        rows = read_jsonl(folder / 'responses.jsonl')
        immutable_json(folder / 'pause_receipt.json', {'process_id': os.getpid(), 'records': 2,
            'prefix_bytes': (folder / 'responses.jsonl').stat().st_size,
            'prefix_sha256': file_digest(folder / 'responses.jsonl'),
            'feature_hashes': {r['feature_path']: file_digest(folder/r['feature_path']) for r in rows},
            'scope': 'The process exits after two fully saved answers.'})
    if tag == 'resumed' and total == 4:
        verify_pause_prefix(folder, receipt)
        write_json(folder / 'resume_check.json', {'passed': True, 'previous_process_id': receipt['process_id'],
            'new_process_id': os.getpid(), 'saved_prefix_unchanged': True,
            'previous_feature_files_unchanged': True, 'total_responses': 4, 'new_responses': 2})
    return {'status': 'stopped_after_two' if total == 2 else 'four_complete', 'tag': tag, 'records': total}


def verify(root):
    items = {tag: inputs(root, tag) for tag in TAGS}
    if any(len(x[3]) != 4 for x in items.values()):
        raise ValueError('All twelve answers must finish before verification')
    engine = inference._HFBackend(items[TAGS[0]][1])
    checks = []
    for tag, (_, _, _, rows) in items.items():
        for row in rows:
            with np.load(root / tag / row['feature_path'], allow_pickle=False) as features:
                checks.append({'tag': tag, **verify_direct(engine, row, features, atol=ATOL, rtol=RTOL)})
    result = {'passed': all(c['status'] == 'passed' for c in checks), 'checks': checks,
        'readable_answers_checked': sum(c['status'] == 'passed' for c in checks), 'new_generations': 0,
        'scope': 'Recalculate answer positions and measurements from saved responses without new answers.'}
    write_json(root / 'direct_forward_checks.json', result)
    return {k:v for k,v in result.items() if k != 'checks'}


def numeric_difference(left, right, atol=ATOL, rtol=RTOL):
    raw_a, raw_b = np.asarray(left), np.asarray(right)
    a, b = raw_a.astype(np.float32), raw_b.astype(np.float32)
    valid = a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    if not valid:
        return {'passed': False, 'finite_and_same_shape': False, 'exact': False,
                'max_absolute_difference': None, 'max_relative_difference': None}
    delta = np.abs(raw_a.astype(np.float64)-raw_b.astype(np.float64))
    scale = np.maximum(np.maximum(np.abs(raw_a), np.abs(raw_b)), 1e-12)
    return {'passed': bool(np.allclose(a,b,atol=atol,rtol=rtol) and np.allclose(b,a,atol=atol,rtol=rtol)),
        'finite_and_same_shape': True, 'exact': bool(np.array_equal(raw_a,raw_b)),
        'max_absolute_difference': float(np.max(delta, initial=0)),
        'max_relative_difference': float(np.max(delta/scale, initial=0))}


def compare_rows(a, b):
    keys = ('record_id', 'source_id', 'structure_id', 'prompt', 'gold', 'response', 'generated_token_ids',
            'answer', 'correct', 'error_type', 'truncated', 'readouts', 'token_alignment',
            'input_tokens', 'output_tokens', 'answer_readout', 'selected_for_panel')
    exact = {key: a[key] == b[key] for key in keys}
    obs_keys = sorted(a['observables'])
    if obs_keys != sorted(b['observables']):
        raise ValueError('Observable fields differ')
    numbers = numeric_difference([a['observables'][k] for k in obs_keys],
                                 [b['observables'][k] for k in obs_keys])
    return {'passed': all(exact.values()) and numbers['passed'], 'exact_fields': exact,
            'observable_fields': obs_keys, 'observables': numbers}


def report(root):
    base_config, _, base_rows = baseline()
    spec = read_json(root / 'repeat_spec.json')
    if protected_hashes() != spec['old_result_hashes']:
        raise ValueError('A previous result file changed')
    sets = {'baseline': (BASELINE, base_rows)}
    same_settings, same_environment = True, True
    base_runtime = read_json(BASELINE / 'runtime.json')
    for tag in TAGS:
        _, cfg, _, rows = inputs(root, tag)
        if len(rows) != 4:
            raise ValueError('Exactly four answers per run are required')
        sets[tag] = (root / tag, rows)
        same_settings &= cfg['model'] == base_config['model'] and cfg['inference'] == base_config['inference']
        runtime = read_json(root / tag / 'runtime.json')
        same_environment &= all(runtime[k] == base_runtime[k] for k in ('environment', 'backend_fingerprint',
                                                                       'inference_code_hash', 'answer_readout_code_hash'))
    direct = read_json(root / 'direct_forward_checks.json')
    check_map = {(c['tag'],c['record_id']):c for c in direct['checks']}
    check_map.update({('baseline',c['record_id']):c for c in read_json(BASELINE/'direct_forward_checks.json')['checks']})
    comparisons = []
    for left, right in combinations(sets, 2):
        left_folder, left_rows = sets[left]
        right_folder, right_rows = sets[right]
        for case, a, b in zip(CASES, left_rows, right_rows):
            item = {'left': left, 'right': right, 'case': case, **compare_rows(a,b)}
            with np.load(left_folder/a['feature_path'],allow_pickle=False) as af, np.load(right_folder/b['feature_path'],allow_pickle=False) as bf:
                if set(af.files) != set(bf.files):
                    raise ValueError('Feature fields differ')
                item['features'] = {k:numeric_difference(af[k],bf[k]) for k in af.files}
            ac, bc = check_map[(left,a['record_id'])], check_map[(right,b['record_id'])]
            item['direct_checks_passed'] = ac['status'] == bc['status'] == 'passed'
            item['answer_scores'] = (numeric_difference(ac['reference_label_logits'],bc['reference_label_logits'])
                                     if item['direct_checks_passed'] else {'passed': False, 'exact': False,
                                         'max_absolute_difference': None, 'max_relative_difference': None})
            item['passed'] &= item['direct_checks_passed'] and item['answer_scores']['passed'] and all(c['passed'] for c in item['features'].values())
            comparisons.append(item)
    resume = read_json(root / 'resumed' / 'resume_check.json')
    verify_pause_prefix(root / 'resumed', read_json(root / 'resumed' / 'pause_receipt.json'))
    new_rows = [r for tag in TAGS for r in sets[tag][1]]
    runtimes = [read_json(root/tag/'runtime.json') for tag in TAGS]
    sessions = [read_json(p) for tag in TAGS for p in (root/tag).glob('session_from_*.json')]
    numbers = [c for p in comparisons for c in [p['observables'], p['answer_scores'], *p['features'].values()]]
    stable = (same_settings and same_environment and direct['passed'] and resume['passed']
              and all(c['passed'] for c in comparisons) and all(r['correct'] for r in new_rows))
    result = {'status': 'twelve_answer_repeat_check_complete', 'date': spec['date'], 'cases': list(CASES),
        'new_experimental_answers': len(new_rows), 'unique_old_questions': 4,
        'readable': sum(r['answer'] is not None for r in new_rows), 'correct': sum(r['correct'] for r in new_rows),
        'truncated': sum(r['truncated'] for r in new_rows), 'stable': bool(stable),
        'same_model_and_answer_settings': bool(same_settings), 'same_recorded_environment': bool(same_environment),
        'all_exact_fields_match': all(all(c['exact_fields'].values()) for c in comparisons),
        'all_numeric_values_exact': all(c['exact'] for c in numbers),
        'all_numeric_values_within_tolerance': all(c['passed'] for c in numbers),
        'max_absolute_feature_difference': max(c['max_absolute_difference'] for p in comparisons for c in p['features'].values()),
        'max_relative_feature_difference': max(c['max_relative_difference'] for p in comparisons for c in p['features'].values()),
        'max_absolute_answer_score_difference': max(c['answer_scores']['max_absolute_difference'] or 0 for c in comparisons),
        'max_absolute_saved_observable_difference': max(c['observables']['max_absolute_difference'] for c in comparisons),
        'pairwise_question_comparisons': len(comparisons), 'atol': ATOL, 'rtol': RTOL,
        'direct_checks_passed': direct['passed'], 'direct_answers_checked': direct['readable_answers_checked'],
        'resume': resume, 'old_files_preserved': True, 'old_files_checked': len(spec['old_result_hashes']),
        'generation_s': sum(r['elapsed_s'] for r in new_rows),
        'measurement_and_processing_s': sum(sum(r['feature_costs'].values()) for r in new_rows),
        'session_wall_s': sum(s['wall_s'] for s in sessions), 'execution_processes': len(sessions),
        'warmup_calls': sum(s['warmup_s'] > 0 for rt in runtimes for s in rt['sessions']),
        'warmup_output_limit_each': 2, 'confirmation_responses': 0, 'rewrite_responses': 0, 'uploads': 0,
        'next_decision': ('The checked settings are stable on these four old questions. They are ready for a separately approved check on the unused eighty questions; the main study is not yet cleared.' if stable else
                          'The repeat check did not meet every fixed requirement. Diagnose the recorded differences before any unused questions.'),
        'limits': 'Four selected old questions on one recorded M5 Pro environment. Not a guarantee for all future questions, other machines, sudden failures during writing, or learned predictor rankings.',
        'comparisons': comparisons}
    write_json(root/'summary.json',result)
    text = ['# Repeating four old questions and reopening a stopped run', '', 'Ruihan Sun | November 20, 2026', '',
        result['next_decision'], '',
        'The model answered old questions 1, 2, 3 and 5 three times, giving twelve new answers. The first two rounds started from scratch. The third round saved answers to questions 1 and 2, exited the program, then reopened it to answer questions 3 and 5. No new question or rewritten question was answered.', '',
        'The explanation prompt, 1024-piece output limit, model, answer-reading rules and recorded computer settings were kept the same. A text piece, also called a token, is often part of a word. The four questions include two correct YES answers and two correct NO answers from the earlier run.', '',
        '| Check | Result |', '|---|---|',
        f"| Readable new answers | {result['readable']}/12 |",
        f"| Correct new answers | {result['correct']}/12 |",
        f"| Cut-off new answers | {result['truncated']}/12 |",
        f"| Full answer text and generated text pieces match | {'Yes' if result['all_exact_fields_match'] else 'No'} |",
        f"| Stored model measurements meet the fixed comparison limits | {'Yes' if result['all_numeric_values_within_tolerance'] else 'No'} |",
        f"| Model measurements are also exactly equal | {'Yes' if result['all_numeric_values_exact'] else 'No'} |",
        f"| Stopping and reopening preserves the first two saved answers | {'Yes' if resume['passed'] else 'No'} |",
        f"| Independent measurement checks | {result['direct_answers_checked']}/12 passed |", '',
        'Each new answer was compared with the earlier saved answer and with the other two new answers to the same question. The comparison covers the whole explanation, the final YES/NO, both reading rules, and the location where model measurements were taken. It does not compare only the final label.', '',
        f"The largest absolute difference in the saved internal data was {result['max_absolute_feature_difference']:.9g}. The largest difference in the separately recalculated YES/NO scores was {result['max_absolute_answer_score_difference']:.9g}. Zero means the compared stored numbers were exactly equal. The accepted numerical limits were fixed before running and were not widened afterward.", '',
        'Independent checks recalculate the measurements using saved answers without generating new answers. The YES/NO score comparison covers the two answer scores; it is not a claim that every possible next-word score was saved and compared.', '',
        '## What to do next', '', result['next_decision'], '',
        'Passing this small check means there is no observed repeatability problem on these four selected questions. It does not establish accuracy on new questions or show that internal model information predicts rewrite failures. The unused eighty-question stage is still needed to measure how many starting answers are correct, how often meaning-preserving rewrites cause errors, and whether a larger study fits the available time.', '',
        'The next eighty questions have not been run. No main-study decision is made here. The checked stop point was between fully saved answers: the program closed after two complete answers and later continued from those files.', '',
        '## Time and preserved files', '',
        f"Generating the twelve answers took {result['generation_s']:.1f} seconds. Collecting and processing measurements took another {result['measurement_and_processing_s']:.1f} seconds. The four recorded execution sessions took {result['session_wall_s']:.1f} seconds including model loading and warmups, excluding software work, separate verification and time between sessions.", '',
        f"The four fresh program starts used {result['warmup_calls']} short warmups, each limited to two text pieces. These are recorded separately from the twelve experimental answers. Reopening the stopped run added only the remaining two experimental answers; its first two saved response records and their measurement files were not rewritten.", '',
        f"All {result['old_files_checked']} recorded files in the four earlier run directories are unchanged. No file was uploaded. No unused question or rewritten question was run.", '',
        'The exact settings and rules are in `repeat_spec.json`; each round has its own raw responses and measurements. `resumed/pause_receipt.json` and `resumed/resume_check.json` record the saved stop point and reopening check. `summary.json` contains all numerical comparisons, and `direct_forward_checks.json` contains independent verification.', '']
    (root/'REPORT.md').write_text('\n'.join(text))
    return {k:v for k,v in result.items() if k != 'comparisons'}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','run','verify','report'])
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--tag',choices=TAGS)
    p.add_argument('--total',type=int,default=4)
    args = p.parse_args()
    if args.action == 'prepare':
        result = prepare(args.run)
    elif args.action == 'run':
        result = run(args.run,args.tag,args.total)
    elif args.action == 'verify':
        result = verify(args.run)
    else:
        result = report(args.run)
    print(result,flush=True)
