"""Fixed local balanced-coverage pilot: reuse 292 labels, add exactly 220."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import uuid

from prompt_fragility import inference as legacy
from prompt_fragility.io import digest, file_digest, read_json, read_jsonl, write_json, write_jsonl
from prompt_fragility.stochastic_design import seed_for, validate_config, measurement_summary
from prompt_fragility.stochastic_runner import collect, load_rows
from prompt_fragility.execution_v2.backend import LabelOnlyBackend
from prompt_fragility.execution_v2.budget import BudgetSession, bounded_child, summary as budget_summary

REPO = Path(__file__).resolve().parents[1]
SOURCE = REPO / 'runs/stochastic_m4_2026-11-22'
DEFAULT_RUN = REPO / 'runs/balanced_pilot_2026-11-22'
LEDGER = REPO / 'private_validation/study_budget_v2.json'
TAG = 'balanced-four-v1:'
PHASE_CAP_S = 10800
REUSED = 292
ADDITIONAL = 220
FAMILIES = ('reorder', 'rename', 'template')


def phase_spending(ledger=LEDGER):
    budget_summary(ledger)
    return sum(s['charged_s'] for s in read_json(ledger)['sessions']
               if s.get('purpose', '').startswith(TAG))


@contextmanager
def phase_session(seconds, purpose, *, ledger=LEDGER):
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('Positive finite request required')
    remaining = PHASE_CAP_S - phase_spending(ledger)
    request = min(seconds, remaining)
    if request <= 0:
        raise ValueError('Three-hour balanced-pilot allowance exhausted')
    status = budget_summary(ledger)
    # Use existing calibration allowance for short checks and the declared
    # contingency for the larger continuation; no old allocations are edited.
    scope = 'calibration' if status['scope_remaining_s']['calibration'] >= request else 'contingency'
    with BudgetSession(ledger, scope, request, TAG + ' ' + purpose) as budget:
        # The ledger lock is now held. Recheck the phase allowance including
        # this durable reservation, to reject concurrent pre-lock changes.
        if phase_spending(ledger) > PHASE_CAP_S:
            raise ValueError('Concurrent phase allocation exceeded')
        yield budget


def code_hashes():
    paths = [Path(__file__), REPO / 'scripts/run_stochastic_m4.py',
             *sorted((REPO / 'src/prompt_fragility').rglob('*.py'))]
    return {str(p.relative_to(REPO)): file_digest(p) for p in paths}


def verify_files(root, files):
    for name, expected in files.items():
        if file_digest(Path(root) / name) != expected:
            raise ValueError(f'Protected file changed: {name}')


def build_plan(pool, old_schedule, seed):
    """Accept input metadata only; never inspect response text, score or cost."""
    sources = [p for p in pool if p['family'] == 'original']
    if len(sources) != 16 or len({p['structure_id'] for p in sources}) != 16:
        raise ValueError('Exactly sixteen original pilot structures required')
    if {p['split'] for p in pool} != {'pilot'}:
        raise ValueError('No main structures are allowed')
    selected, seen = [], set()
    for row in old_schedule:
        if row['role'] != 'measurement':
            continue
        key = (row['structure_id'], row['block'], row['family'], row['pool_record_id'])
        if row['family'] == 'original' or key not in seen:
            selected.append(deepcopy(row))
            seen.add(key)
    seeds = {r['sample_seed'] for r in old_schedule}
    low_seeds = {s % 2**32 for s in seeds}
    pending = defaultdict(list)
    for source in sources:
        gid = source['structure_id']
        for block in ('A', 'B'):
            for family in FAMILIES:
                variants = sorted((p for p in pool if p['structure_id'] == gid and p['family'] == family),
                                  key=lambda p: p['record_id'])
                if len(variants) != 4 or len({p['prompt'] for p in variants}) != 4:
                    raise ValueError('Four distinct frozen variants required')
                for index, base in enumerate(variants):
                    if (gid, block, family, base['record_id']) in seen:
                        continue
                    identity = ['balanced-four-v1', gid, block, base['record_id']]
                    counter = 0
                    sample_seed = seed_for(seed, *identity, counter)
                    while sample_seed in seeds or sample_seed % 2**32 in low_seeds:
                        counter += 1
                        sample_seed = seed_for(seed, *identity, counter)
                    seeds.add(sample_seed); low_seeds.add(sample_seed % 2**32)
                    row = deepcopy(base)
                    row.update(record_id='balanced_' + digest(identity)[:32],
                               pool_record_id=base['record_id'], role='measurement', block=block,
                               draw=index, repeat=0, level=4, repeat_of=None, sample_seed=sample_seed)
                    pending[gid].append(row)
    # Round robin over the original input-stratified source order. The first
    # four missing answers therefore span the four input strata.
    extra = [pending[s['structure_id']][j]
             for j in range(max(map(len, pending.values()), default=0))
             for s in sources if j < len(pending[s['structure_id']])]
    schedule = selected + extra
    ids = [r['record_id'] for r in schedule]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate answer identity')
    for source in sources:
        for block in ('A', 'B'):
            part = [r for r in schedule if r['structure_id'] == source['structure_id'] and r['block'] == block]
            if Counter(r['family'] for r in part) != {f: 4 for f in ('original', *FAMILIES)}:
                raise ValueError('Unbalanced answer counts')
            for family in FAMILIES:
                if len({r['pool_record_id'] for r in part if r['family'] == family}) != 4:
                    raise ValueError('Incomplete variant coverage')
    if len(selected) != REUSED or len(extra) != ADDITIONAL:
        raise ValueError('Authorized reuse/addition count changed')
    return selected, extra


def prepare(root):
    if root.exists() and any(root.iterdir()):
        raise ValueError('Use a new directory; preserve existing results')
    sealed = read_json(SOURCE / 'FINAL_MANIFEST.json')
    verify_files(SOURCE, sealed['files'])
    prior_spec = read_json(SOURCE / 'extension_spec.json')
    verify_files(REPO, prior_spec['code_hashes'])
    protected = read_json(SOURCE / 'protected_prior_files.json')
    verify_files(REPO, protected)
    config = validate_config(read_json(SOURCE / 'config.json'))
    pool, old_schedule = read_jsonl(SOURCE / 'pool.jsonl'), read_jsonl(SOURCE / 'schedule.jsonl')
    old_rows = load_rows(SOURCE, old_schedule, config)
    if len(old_rows) != 536 or any(r['synthetic'] for r in old_rows):
        raise ValueError('Complete real m4 reference required')
    selected, extra = build_plan(pool, old_schedule, config['measurement']['seed'])
    raw_by_id = {json.loads(line)['record_id']: line for line in
                 (SOURCE / 'responses.jsonl').read_bytes().splitlines(keepends=True)}
    inherited = b''.join(raw_by_id[r['record_id']] for r in selected)
    protected.update({str(p): file_digest(p) for p in sorted(SOURCE.rglob('*'))
                      if p.is_file() and '__pycache__' not in p.parts})
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / 'protected_prior_files.json', protected)
    ledger_before = read_json(LEDGER)
    if ledger_before['sessions'] and ledger_before['sessions'][-1]['status'] == 'active':
        ledger_before['preparation_session_id'] = ledger_before['sessions'][-1]['session_id']
        ledger_before['sessions'] = ledger_before['sessions'][:-1]
    write_json(root / 'ledger_before.json', ledger_before)
    for name in ('config.json', 'pool.jsonl', 'case_list.json', 'excluded_from_main.json'):
        shutil.copyfile(SOURCE / name, root / name)
    shutil.copyfile(SOURCE / 'reference_runtime.json', root / 'reference_runtime.json')
    for name in ('inherited_responses.jsonl', 'responses.jsonl'):
        (root / name).write_bytes(inherited)
    write_jsonl(root / 'schedule.jsonl', selected + extra)
    write_jsonl(root / 'additional_schedule.jsonl', extra)
    write_json(root / 'reuse_map.json', {
        'rule': 'Earliest original schedule entry within the same structure, block and variant; all original measurements retained',
        'source': str(SOURCE), 'source_responses_sha256': file_digest(SOURCE / 'responses.jsonl'),
        'reused_record_ids': [r['record_id'] for r in selected],
        'unused_old_measurement_record_ids': [r['record_id'] for r in old_schedule
             if r['role'] == 'measurement' and r['record_id'] not in {x['record_id'] for x in selected}],
        'primary_feature_record_ids': [r['record_id'] for r in old_schedule if r['role'] == 'feature'],
        'counts': {'reused': REUSED, 'additional': ADDITIONAL,
                   'additional_by_family': dict(Counter(r['family'] for r in extra))},
        'old_records_deleted_or_rescored': False,
    })
    write_json(root / 'execution.json', {
        'measurement_design': 'balanced-four-v1', 'model_settings_unchanged': True,
        'target': 'signed equally weighted mean degradation; uniform finite four-variant pools',
        'structures': 16, 'reused_answers': REUSED, 'new_answers': ADDITIONAL,
        'feature_responses_separate': True, 'phase_cap_s': PHASE_CAP_S,
        'planning_target_s': 216000, 'hard_cap_s': 234000,
        'budget_policy': 'Charge checks/first four to available calibration; charge continuation to contingency if needed; cumulative phase cap applies across both',
        'legacy_config_fields': 'Old draw design and budget fields are provenance only; this execution specification governs coverage and runtime',
        'main_authorized': False, 'uploads_authorized': False,
    })
    for relative in code_hashes():
        dest = root / 'source_snapshot' / relative; dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / relative, dest)
    program = REPO / 'private_validation/balanced_program_checks.json'
    if program.exists(): shutil.copyfile(program, root / 'program_checks.json')
    test = REPO / 'tests/test_balanced_pilot.py'
    if test.exists():
        dest = root / 'source_snapshot/tests' / test.name; dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(test, dest)
    spec = {'schema_version': 1, 'code_hashes': code_hashes(),
            'files': {str(p.relative_to(root)): file_digest(p) for p in sorted(root.rglob('*'))
                      if p.is_file() and p.name != 'responses.jsonl'},
            'config_hash': config['config_hash'], 'inherited_prefix_bytes': len(inherited),
            'inherited_prefix_sha256': hashlib.sha256(inherited).hexdigest(),
            'measurement_design': 'balanced-four-v1', 'reused_answers': REUSED,
            'additional_answers': ADDITIONAL, 'main_authorized': False, 'uploads_authorized': False}
    spec['package_hash'] = digest(spec)
    write_json(root / 'balanced_spec.json', spec)
    return {'package_hash': spec['package_hash'], 'new_answers': 0, 'reused_answers': REUSED}


def inputs(root):
    spec = read_json(root / 'balanced_spec.json')
    if spec['package_hash'] != digest({k: v for k, v in spec.items() if k != 'package_hash'}):
        raise ValueError('Package changed')
    if spec['code_hashes'] != code_hashes(): raise ValueError('Code changed after freeze')
    verify_files(root, spec['files'])
    config = validate_config(read_json(root / 'config.json'))
    selected, extra = build_plan(read_jsonl(root / 'pool.jsonl'), read_jsonl(SOURCE / 'schedule.jsonl'),
                                config['measurement']['seed'])
    schedule = read_jsonl(root / 'schedule.jsonl')
    if config['config_hash'] != spec['config_hash'] or schedule != selected + extra:
        raise ValueError('Frozen configuration or balanced schedule changed')
    return spec, config, schedule


def validated_rows(root, schedule, config, spec, *, repair=False, production=True):
    raw = (root / 'responses.jsonl').read_bytes()
    if hashlib.sha256(raw[:spec['inherited_prefix_bytes']]).hexdigest() != spec['inherited_prefix_sha256']:
        raise ValueError('Inherited response bytes changed')
    rows = load_rows(root, schedule, config, allow_partial=True)
    if len(rows) < REUSED: raise ValueError('Missing inherited answers')
    if production and any(r['synthetic'] for r in rows): raise ValueError('Synthetic scientific data')
    for row in rows[REUSED:]:
        if (row.get('measurement_diagnostics') != 'not_collected_label_only_v2'
                or row['observables'] != {} or row['token_alignment'] is not None
                or row['feature_path'] is not None or row.get('validation_only', False)
                or any(row['feature_costs'][k] != 0 for k in ('prompt_s', 'answer_s', 'confidence_s'))):
            raise ValueError('Unexpected feature/engineering data in new labels')
    if repair: rows = load_rows(root, schedule, config, repair=True)
    return rows


def status(root):
    spec, config, schedule = inputs(root)
    rows = validated_rows(root, schedule, config, spec)
    return {'package_hash': spec['package_hash'], 'new_answers': len(rows)-REUSED,
            'reused_answers': REUSED, 'complete': len(rows) == 512,
            'phase_charged_s': phase_spending(), 'budget': budget_summary(LEDGER),
            'main_started': False, 'uploads': 0}


def check_first_four(root):
    spec, config, schedule = inputs(root)
    rows = validated_rows(root, schedule, config, spec)
    if len(rows) != REUSED + 4: raise ValueError('Require exactly four new answers')
    if legacy._read_responses(root / 'responses.jsonl')[1] is not None:
        raise ValueError('Incomplete first-four write')
    runtime = read_json(root / 'runtime.json')
    if len(runtime['sessions']) != 1 or runtime['sessions'][0].get('new_records') != 4:
        raise ValueError('First-four worker did not close successfully')
    verify_files(REPO, read_json(root / 'protected_prior_files.json'))
    result = {'passed': True, 'check_pid': os.getpid(), 'worker_pid': runtime['sessions'][0]['pid'],
              'records': 4, 'first_four_ids': [r['record_id'] for r in rows[REUSED:]],
              'prefix_bytes': (root / 'responses.jsonl').stat().st_size,
              'prefix_sha256': file_digest(root / 'responses.jsonl'),
              'scope': 'Fresh-process parser, identity, durable prefix and prior-file checks; not an accuracy gate'}
    if result['check_pid'] == result['worker_pid']: raise ValueError('Fresh process required')
    path = root / 'preflight.json'
    if path.exists(): raise ValueError('Preserve existing preflight result')
    write_json(path, result)
    return result


def worker(root, deadline, token, total):
    if not token or token != os.environ.get('FRAGILITY_BALANCED_WORKER_TOKEN'):
        raise ValueError('Authorized budget wrapper required')
    if total not in (4, ADDITIONAL): raise ValueError('Only first four or fixed completion is allowed')
    spec, config, schedule = inputs(root)
    rows = validated_rows(root, schedule, config, spec, repair=True)
    if len(rows) >= REUSED + total: return {'new_records': 0, 'stage_complete': True}
    if total == ADDITIONAL:
        preflight = read_json(root / 'preflight.json')
        raw = (root / 'responses.jsonl').read_bytes()
        if (not preflight['passed'] or os.getpid() == preflight['worker_pid']
                or hashlib.sha256(raw[:preflight['prefix_bytes']]).hexdigest() != preflight['prefix_sha256']):
            raise ValueError('Resume prefix/identity failed')
    import torch
    torch.use_deterministic_algorithms(False)
    environment = legacy._environment('hf', 'mps')
    reference = read_json(root / 'reference_runtime.json')
    if environment != reference['environment']: raise ValueError('Runtime environment changed')
    identity = {'environment': environment, 'config_hash': config['config_hash'],
                'schedule_hash': digest(schedule), 'code_hashes': code_hashes(),
                'execution': 'balanced-four-v1-label-only'}
    path = root / 'runtime.json'
    runtime = read_json(path) if path.exists() else {**identity, 'sessions': []}
    if any(runtime[k] != v for k, v in identity.items()): raise ValueError('Resume runtime changed')
    start = time.monotonic(); engine = LabelOnlyBackend(config); engine.deadline = deadline
    if engine.fingerprint != reference['backend_fingerprint']: raise ValueError('Model/tokenizer changed')
    engine.warmup()
    if total == ADDITIONAL:
        write_json(root / 'resume_check.json', {
            'passed': True, 'prior_worker_pid': preflight['worker_pid'], 'new_worker_pid': os.getpid(),
            'first_four_prefix_unchanged': True, 'runtime_and_backend_unchanged': True,
            'records_before_continuation': len(rows), 'additional_check_answers': 0})
    runtime['sessions'].append({'pid': os.getpid(), 'initial_records': len(rows),
                               'loading_and_warmup_s': time.monotonic()-start, 'target_new_total': total})
    write_json(path, runtime)
    result = collect(config, schedule, root, 'm4', engine, deadline=deadline,
                     max_records=REUSED+total-len(rows))
    verified = validated_rows(root, schedule, config, spec)
    runtime['sessions'][-1].update(result, worker_wall_s=time.monotonic()-start)
    write_json(path, runtime)
    return {**result, 'total_new_answers': len(verified)-REUSED}


def run(root, approved, package_hash, total, session_s):
    spec, config, schedule = inputs(root)
    auth = read_json(root / 'AUTHORIZATION.json') if (root / 'AUTHORIZATION.json').exists() else {}
    if (not approved or package_hash != spec['package_hash'] or auth.get('package_hash') != spec['package_hash']
            or auth.get('additional_answers') != ADDITIONAL or auth.get('reused_answers') != REUSED
            or auth.get('local_inference_authorized') is not True):
        raise ValueError('Authorization for the fixed balanced pilot is required')
    if total not in (4, ADDITIONAL): raise ValueError('Only first four or fixed completion is allowed')
    rows = validated_rows(root, schedule, config, spec)
    if len(rows) >= REUSED+total: return {'new_answers': 0, 'requested_stage_complete': True}
    if total == ADDITIONAL and not (root / 'preflight.json').exists():
        raise ValueError('First-four check required before continuation')
    request = min(session_s, PHASE_CAP_S-phase_spending()-120)
    if request < 240: return {'status': 'insufficient_phase_allowance'}
    with phase_session(request, f'Generate fixed missing labels through {total}') as budget:
        token = uuid.uuid4().hex
        env = dict(os.environ, FRAGILITY_BALANCED_WORKER_TOKEN=token, HF_HUB_OFFLINE='1',
                   TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1',
                   PYTORCH_ENABLE_MPS_FALLBACK='0', PYTORCH_MPS_FAST_MATH='0')
        deadline = budget.start+budget.allowance-30
        command = [sys.executable, str(Path(__file__).resolve()), '_worker', '--run', str(root),
                   '--deadline', str(deadline), '--worker-token', token, '--total', str(total)]
        result = bounded_child(command, deadline=deadline, cwd=REPO, env=env)
    return {**result, 'phase_charged_s': phase_spending(), 'budget': budget_summary(LEDGER)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'status', 'check-first-four', 'run', '_worker'])
    parser.add_argument('--run', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--authorize-local-inference', action='store_true')
    parser.add_argument('--package-sha256')
    parser.add_argument('--total', type=int, default=4)
    parser.add_argument('--session-seconds', type=float, default=10800)
    parser.add_argument('--deadline', type=float, default=0)
    parser.add_argument('--worker-token')
    args = parser.parse_args(); root = args.run.resolve()
    try:
        if args.action == 'prepare':
            with phase_session(120, 'Prepare frozen balanced package; no inference'): result = prepare(root)
        elif args.action == 'status': result = status(root)
        elif args.action == 'check-first-four':
            with phase_session(120, 'Fresh-process first-four saving/recovery check; no inference'):
                result = check_first_four(root)
        elif args.action == '_worker': result = worker(root, args.deadline, args.worker_token, args.total)
        else: result = run(root, args.authorize_local_inference, args.package_sha256, args.total, args.session_seconds)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, RuntimeError, FileNotFoundError, BlockingIOError) as exc:
        parser.exit(2, f'error: {exc}\n')


if __name__ == '__main__': main()
