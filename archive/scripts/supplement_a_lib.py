"""Fixed Supplement A inputs and saved-data checks; never loads a model."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import importlib.util
from pathlib import Path

from prompt_fragility import inference as legacy
from prompt_fragility.io import digest, file_digest, read_json, read_jsonl, write_json, write_jsonl
from prompt_fragility.signed_main import validate_config as validate_main_config
from prompt_fragility.stochastic_design import seed_for
from prompt_fragility.stochastic_runner import load_rows
from prompt_fragility.execution_v2.budget import summary

REPO = Path(__file__).resolve().parents[1]
MAIN = REPO / 'runs/signed_main_120_2026-11-22'
RUN = REPO / 'runs/supplement_a_36_2026-11-23'
PREP = REPO / 'private_validation/supplement_a_preparation_2026-11-23'
LEDGER = REPO / 'private_validation/study_budget_v2.json'
LEGACY = REPO / 'private_validation/signed_main_execution_2026-11-22'
FAMILIES = ('reorder', 'rename', 'template')
TOTAL = 1152
VERSION = 'supplement-a-fixed-36-v1'


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def code_hashes():
    paths = [REPO/'scripts'/p for p in ('supplement_a_lib.py', 'run_supplement_a.py', 'analyze_supplement_a.py')]
    paths += sorted((REPO/'src/prompt_fragility').rglob('*.py'))
    paths += [LEGACY/p for p in ('parallel_main_memory_v2.py', 'mps_cache_guard.py')]
    paths += [REPO/'private_validation/checker.py', REPO/'tests/test_supplement_a.py']
    return {str(p.relative_to(REPO)): file_digest(p) for p in paths}


def verify_files(root, hashes):
    for rel, expected in hashes.items():
        if file_digest(Path(root)/rel) != expected:
            raise ValueError('Frozen file changed: '+rel)


def validate_config(config):
    expected = validate_main_config(read_json(MAIN/'config.json'))
    expected.pop('config_hash')
    expected['supplement_a'] = {'version': VERSION, 'test_questions': 36, 'new_answers': TOTAL,
        'blocks': ['C', 'D'], 'seed': 2026112307, 'primary_view': 'combined',
        'new_feature_answers': 0, 'predictor_refits': 0, 'analysis_reserve_s': 3600,
        'outcome_dependent_stopping': False}
    expected['config_hash'] = digest(expected)
    if config != expected:
        raise ValueError('Fixed Supplement A settings changed')
    return config


def make_config():
    c = deepcopy(read_json(MAIN/'config.json')); c.pop('config_hash')
    c['supplement_a'] = {'version': VERSION, 'test_questions': 36, 'new_answers': TOTAL,
        'blocks': ['C', 'D'], 'seed': 2026112307, 'primary_view': 'combined',
        'new_feature_answers': 0, 'predictor_refits': 0, 'analysis_reserve_s': 3600,
        'outcome_dependent_stopping': False}
    c['config_hash'] = digest(c)
    return validate_config(c)


def historical_identities():
    """Inventory complete historical records; preserve evidence of partial tails."""
    seeds = set(); ids = set(); files = {}; tails = []
    for p in sorted((REPO/'runs').rglob('*.jsonl')):
        if p.name != 'responses.jsonl' and 'schedule' not in p.name:
            continue
        if RUN in p.parents:
            continue
        files[str(p.relative_to(REPO))] = file_digest(p)
        if p.name == 'responses.jsonl':
            rows, recovery = legacy._read_responses(p)
            if recovery:
                tails.append({'path': str(p.relative_to(REPO)), 'recovery': list(recovery)})
        else:
            rows = read_jsonl(p)
        for r in rows:
            if 'sample_seed' in r:
                seeds.add(r['sample_seed'] % 2**32)
            if 'record_id' in r:
                ids.add(r['record_id'])
    return seeds, ids, {'files': files, 'partial_tails_not_modified': tails,
                        'unique_seed_residues': len(seeds), 'unique_record_ids': len(ids)}


def build_schedule(pool, source_ids, config, used_seeds, used_ids):
    if len(source_ids) != 36 or len(set(source_ids)) != 36:
        raise ValueError('Exactly 36 frozen test questions required')
    by_source = {sid: [p for p in pool if p['source_id'] == sid] for sid in source_ids}
    seen_seeds = set(used_seeds); seen_ids = set(used_ids); result = []
    # A round spans all questions. Families rotate together within each source.
    for block in ('C', 'D'):
        for draw in range(4):
            for sid in source_ids:
                originals = [p for p in by_source[sid] if p['family'] == 'original']
                variants = sorted((p for p in by_source[sid] if p['family'] != 'original'),
                                  key=lambda p: p['panel_order'])
                if len(originals) != 1 or len(variants) != 12:
                    raise ValueError('Complete unchanged original and rewrite pool required')
                for base in [originals[0], *variants[draw*3:draw*3+3]]:
                    identity = [VERSION, sid, block, base['record_id'], draw]
                    rid = 'supp_a_'+digest(identity)[:32]
                    if rid in seen_ids:
                        raise ValueError('Historical record identity collision')
                    counter = 0
                    seed = seed_for(config['supplement_a']['seed'], *identity, counter)
                    while seed % 2**32 in seen_seeds:
                        counter += 1
                        seed = seed_for(config['supplement_a']['seed'], *identity, counter)
                    seen_ids.add(rid); seen_seeds.add(seed % 2**32)
                    row = deepcopy(base)
                    row.update(record_id=rid, pool_record_id=base['record_id'], role='measurement',
                        block=block, draw=draw, repeat=0, repeat_of=None, level=4, sample_seed=seed)
                    result.append(row)
    validate_schedule(result, pool, source_ids, used_seeds, used_ids)
    return result


def validate_schedule(schedule, pool, source_ids, used_seeds=(), used_ids=()):
    if len(schedule) != TOTAL or len(set(source_ids)) != 36:
        raise ValueError('Fixed 1152-answer panel required')
    lookup = {p['record_id']: p for p in pool}
    if len({r['record_id'] for r in schedule}) != TOTAL or len({r['sample_seed'] % 2**32 for r in schedule}) != TOTAL:
        raise ValueError('Duplicate identity or random seed')
    if set(used_ids) & {r['record_id'] for r in schedule} or set(used_seeds) & {r['sample_seed'] % 2**32 for r in schedule}:
        raise ValueError('Historical identity or seed reused')
    if Counter(r['source_id'] for r in schedule) != Counter({sid:32 for sid in source_ids}):
        raise ValueError('Source coverage changed')
    for r in schedule:
        base = lookup[r['pool_record_id']]
        for k in ('source_id', 'structure_id', 'split', 'family', 'prompt', 'gold', 'variant', 'ast'):
            if r.get(k) != base.get(k):
                raise ValueError('Source input changed: '+k)
        if r['split'] != 'test' or r['role'] != 'measurement' or r['block'] not in ('C','D'):
            raise ValueError('Test-only label measurement required')
    for sid in source_ids:
        for block in ('C','D'):
            records = [r for r in schedule if r['source_id']==sid and r['block']==block]
            if Counter(r['family'] for r in records) != Counter({f:4 for f in ('original',*FAMILIES)}):
                raise ValueError('Unbalanced family or block')
            variants = [r['pool_record_id'] for r in records if r['family']!='original']
            if len(set(variants)) != 12:
                raise ValueError('Each rewrite must appear once per new block')


def validated_rows(root, schedule, config, *, repair=False, production=True):
    root = Path(root)
    # Validate all complete rows BEFORE a repair. Retain the original partial log.
    rows = load_rows(root, schedule, config, allow_partial=repair)
    for r in rows:
        if production and r.get('synthetic') is not False:
            raise ValueError('Synthetic fixtures cannot be scientific responses')
        if (r['role'] != 'measurement' or r.get('measurement_diagnostics') != 'not_collected_label_only_v2'
                or r.get('observables') != {} or r.get('token_alignment') is not None
                or r.get('feature_path') is not None or r.get('representation_kind') is not None):
            raise ValueError('Only the frozen label-measurement path is allowed')
    _, recovery = legacy._read_responses(root/'responses.jsonl')
    if recovery and repair:
        raw = (root/'responses.jsonl').read_bytes()
        backup = root/'recovery'/('interrupted_'+file_digest(root/'responses.jsonl')+'.jsonl')
        backup.parent.mkdir(exist_ok=True)
        if not backup.exists():
            with backup.open('xb') as stream:
                stream.write(raw)
        rows = load_rows(root, schedule, config, repair=True)
    return rows


def verify_history(root):
    root = Path(root)
    verify_files(REPO, read_json(root/'protected_before.json'))
    before = read_json(root/'ledger_before.json')['sessions']
    if read_json(LEDGER)['sessions'][:len(before)] != before:
        raise ValueError('Historical accounting changed')


def inputs(root, *, history=False):
    root = Path(root); package = read_json(root/'package.json')
    if package['package_hash'] != digest({k:v for k,v in package.items() if k!='package_hash'}):
        raise ValueError('Package identity changed')
    verify_files(root, package['files'])
    if package['code_hashes'] != code_hashes():
        raise ValueError('Code differs from checked executable package')
    config = validate_config(read_json(root/'config.json'))
    schedule = read_jsonl(root/'schedule.jsonl')
    if config['config_hash'] != package['config_hash']:
        raise ValueError('Configuration identity changed')
    validate_schedule(schedule, read_jsonl(root/'pool.jsonl'), read_json(root/'source_ids.json'))
    if history:
        verify_history(root)
    return package, config, schedule


def prepare(root):
    import analyze_supplement_a as analysis
    root = Path(root)
    if root.exists() and any(root.iterdir()):
        raise ValueError('Use an empty new directory; preserve previous attempts')
    checks = read_json(PREP/'PROGRAM_CHECKS.json')
    if checks.get('passed') is not True or checks.get('model_calls') != 0 or checks.get('code_hashes') != code_hashes():
        raise ValueError('Passing offline checks for current code required')
    verify_files(REPO, read_json(PREP/'protected_before.json'))
    receipt = read_json(MAIN/'analysis/predictions_frozen.json')
    verify_files(MAIN/'analysis', receipt['files'])
    predictions = read_json(MAIN/'analysis'/receipt['predictions_file'])
    source_ids = predictions['H1']['source_ids']
    pool = [p for p in read_jsonl(MAIN/'pool.jsonl') if p['source_id'] in source_ids]
    config = make_config()
    seeds, ids, inventory = historical_identities()
    schedule = build_schedule(pool, source_ids, config, seeds, ids)
    checker = module(REPO/'private_validation/checker.py', 'supplement_checker')
    if any(checker.check_problem(p['ast'])['answer'] != p['gold'] for p in pool):
        raise ValueError('Independent truth-table checker disagrees')
    raw = read_jsonl(MAIN/'responses.jsonl')
    if file_digest(MAIN/'responses.jsonl') != receipt['main_responses_sha256']:
        raise ValueError('Original responses changed')
    old = [r for r in raw if r['source_id'] in source_ids and r['role']=='measurement']
    old_check = analysis.check_old(old, predictions, read_json(MAIN/'analysis/results.json'))
    root.mkdir(parents=True, exist_ok=True)
    write_json(root/'config.json', config); write_jsonl(root/'schedule.jsonl', schedule)
    write_jsonl(root/'pool.jsonl', pool); write_jsonl(root/'old_measurements.jsonl', old)
    write_json(root/'source_ids.json', source_ids); write_json(root/'predictions.json', predictions)
    write_json(root/'historical_identities.json', inventory)
    write_json(root/'old_only_check.json', old_check)
    write_json(root/'reference_runtime.json', read_json(MAIN/'reference_runtime.json'))
    write_json(root/'protected_before.json', read_json(PREP/'protected_before.json'))
    write_json(root/'ledger_before.json', read_json(PREP/'ledger_before.json'))
    write_json(root/'program_checks.json', checks)
    write_json(root/'runtime.json', {'sessions': []})
    for rel in code_hashes():
        dest = root/'source_snapshot'/rel; dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((REPO/rel).read_bytes())
    for name in ('SUPPLEMENT_A_PROTOCOL_2026-11-23.md','SUPPLEMENT_A_RUNBOOK_2026-11-23.md'):
        dest = root/'source_snapshot/docs'/name; dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((REPO/'docs'/name).read_bytes())
    write_json(root/'execution_spec.json', {'version':VERSION, 'new_answers':TOTAL,
        'old_measurements':len(old), 'source_count':36, 'primary_view':'combined',
        'through_stages':[2,4,TOTAL], 'workers':2, 'new_feature_answers':0,
        'analysis_reserve_s':3600, 'main_inference_authorized':False, 'uploads_authorized':False})
    frozen = {str(p.relative_to(root)): file_digest(p) for p in root.rglob('*')
              if p.is_file() and p.name!='runtime.json'}
    package = {'version':VERSION,'config_hash':config['config_hash'],'files':frozen,
               'code_hashes':code_hashes(),'new_answers':TOTAL,'prepared_without_model_calls':True}
    package['package_hash'] = digest(package)
    write_json(root/'package.json',package)
    write_json(root/'AUTHORIZATION.example.json',{'package_hash':package['package_hash'],
        'new_answers':TOTAL,'supplement_inference_authorized':False,'uploads_authorized':False,
        'approval_reference':'Awaiting user confirmation of the executable package.'})
    return {'package_hash':package['package_hash'],'scheduled_answers':len(schedule),
            'old_measurements':len(old),'truth_checked_pool_rows':len(pool),'model_calls':0}


def forecast(root, saved, budget=None):
    budget = summary(LEDGER) if budget is None else budget
    # Conservative recent main throughput; update only after >=100 new answers.
    seconds_per_answer = 1.9811397596875193*3600/246
    sessions = read_json(Path(root)/'runtime.json')['sessions']
    completed = [s for s in sessions if s.get('worker_wall_s') is not None and s.get('new_published',0)>0]
    n = sum(s['new_published'] for s in completed)
    if n >= 100:
        seconds_per_answer = max(seconds_per_answer, sum(s['worker_wall_s'] for s in completed)/n)
    remaining = (TOTAL-saved)*seconds_per_answer*1.25
    projected = budget['charged_s']+remaining+3600
    return {'remaining_collection_with_headroom_s':remaining,'analysis_reserve_s':3600,
        'projected_total_s':projected,'within_plan':projected<=216000,'within_hard_cap':projected<=234000,
        'uses_outcomes':False}
