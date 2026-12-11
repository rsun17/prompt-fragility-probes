"""Independent arithmetic audit after the fixed Supplement A run has finished.

No language-model calls, fitting, selection, or changes to previous results.
The frozen answer parser is replayed by the production integrity checks;
all numerical results below are recalculated directly from saved booleans.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'scripts'))
sys.path.insert(0, str(REPO / 'src'))
import supplement_a_lib as lib
from prompt_fragility.execution_v2.budget import BudgetSession, summary
from prompt_fragility.inference import dual_readouts
from prompt_fragility.io import digest, file_digest, read_json, read_jsonl

ROOT = lib.RUN
FAMILIES = ('original', 'reorder', 'rename', 'template')
OUTPUT = ROOT / 'POST_RUN_VERIFICATION.json'


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


def table(rows, ids, policy):
    groups = {sid: {family: [] for family in FAMILIES} for sid in ids}
    for row in rows:
        groups[row['source_id']][row['family']].append(row['readouts'][policy]['correct'])
    cells = [[groups[sid][family] for family in FAMILIES] for sid in ids]
    assert len({len(cell) for group in cells for cell in group}) == 1
    accuracy = np.asarray([[sum(cell)/len(cell) for cell in group] for group in cells])
    declines = accuracy[:, [0]] - accuracy[:, 1:]
    return np.column_stack((declines.mean(axis=1), declines))


def audit():
    completion = read_json(ROOT / 'RUN_COMPLETED.json')
    assert completion['completed'] is True
    package, config, schedule = lib.inputs(ROOT, history=True)
    new = lib.validated_rows(ROOT, schedule, config)
    old = read_jsonl(ROOT / 'old_measurements.jsonl')
    pred = read_json(ROOT / 'predictions.json')
    result = read_json(ROOT / 'analysis/results.json')
    ids = pred['H1']['source_ids']
    assert len(ids) == len(set(ids)) == 36
    assert len(new) == len(old) == 1152
    assert Counter(r['block'] for r in new) == {'C': 576, 'D': 576}
    assert Counter(r['family'] for r in new) == {f:288 for f in FAMILIES}
    assert Counter(r['source_id'] for r in new) == {sid:32 for sid in ids}
    assert len({r['record_id'] for r in old + new}) == 2304
    assert len({r['sample_seed'] % 2**32 for r in old + new}) == 2304
    assert [r['record_id'] for r in new] == [r['record_id'] for r in schedule]
    for row in old + new:
        assert row['synthetic'] is False and row['role'] == 'measurement'
        assert row['row_hash'] == digest({k:v for k,v in row.items() if k != 'row_hash'})
        assert row['readouts'] == dual_readouts(row['response'], row['truncated'], row['gold'])
    for sid in ids:
        variants = Counter(r['pool_record_id'] for r in new if r['source_id'] == sid and r['family'] != 'original')
        assert len(variants) == 12 and set(variants.values()) == {2}

    ix = np.random.default_rng(2026112205).integers(36, size=(10000, 36))
    assert hashlib.sha256(ix.tobytes()).hexdigest() == result['bootstrap_indices_sha256']
    targets = {}; gains = {}; checks = {}
    half_blocks = {'old': ('A',), 'new': ('C',), 'combined': ('A', 'C')}
    for view, rows in {'old':old, 'new':new, 'combined':old + new}.items():
        recorded = result['views'][view]
        targets[view] = table(rows, ids, 'normalized_answer_v1')
        joint = []
        for j, key in enumerate(('H1', 'H2_reorder', 'H2_rename', 'H2_template')):
            assert pred[key]['source_ids'] == ids
            y = targets[view][:, j]
            b = np.asarray(pred[key]['baseline']); a = np.asarray(pred[key]['augmented'])
            baseline_loss = np.square(y-b); augmented_loss = np.square(y-a)
            gain = baseline_loss - augmented_loss
            ci = np.percentile(np.take(gain, ix).mean(axis=1), [2.5, 97.5])
            rec = recorded['H1'] if j == 0 else recorded['H2'][FAMILIES[j]]
            for k, val in {'targets':y, 'baseline_mse':baseline_loss.mean(), 'augmented_mse':augmented_loss.mean(),
                    'per_group_improvement':gain, 'paired_mse_improvement':gain.mean(), 'interval_95':ci}.items():
                close(val, rec[k])
            if j == 0:
                gains[view] = gain
            else:
                joint.append(gain)
        joint = np.mean(joint, axis=0)
        close(joint.mean(), recorded['H2_joint']['mean_paired_mse_improvement'])
        close(np.percentile(joint[ix].mean(axis=1), [2.5,97.5]), recorded['H2_joint']['interval_95'])
        strict_y = table(rows, ids, 'strict_final_v1')[:,0]
        strict_gain = (strict_y-np.asarray(pred['H1']['baseline']))**2 - (strict_y-np.asarray(pred['H1']['augmented']))**2
        close(strict_gain.mean(), recorded['strict_parser_H1']['paired_mse_improvement'])
        close(np.percentile(strict_gain[ix].mean(axis=1),[2.5,97.5]), recorded['strict_parser_H1']['interval_95'])
        left = table([r for r in rows if r['block'] in half_blocks[view]], ids, 'normalized_answer_v1')
        right = table([r for r in rows if r['block'] not in half_blocks[view]], ids, 'normalized_answer_v1')
        for j, family in enumerate(('mean', *FAMILIES[1:])):
            mid = (left[:,j]+right[:,j])/2
            uncertainty = (left[:,j]-right[:,j])**2/4
            ratio = uncertainty.mean()/mid.var(ddof=1)
            rec = recorded['measurement_diagnostics'][family]
            close(ratio, rec['ratio'])
            close(100*np.mean(np.abs(left[:,j]-right[:,j])), rec['mean_absolute_half_difference_pp'])
            v = mid[ix].var(axis=1, ddof=1); defined = v > 0
            ratios = uncertainty[ix].mean(axis=1)[defined]/v[defined]
            close(np.percentile(ratios,[2.5,97.5]),rec['interval_95'])
        counts = Counter('correct' if r['correct'] else 'readable_wrong' if r['answer'] is not None else 'truncated' if r['truncated'] else 'other_unreadable' for r in rows)
        assert sum(counts.values()) == len(rows)
        for key in ('correct','readable_wrong','truncated','other_unreadable'):
            assert counts[key] == recorded['answer_counts'][key]
        for j,f in enumerate(FAMILIES[1:], 1):
            close(100*targets[view][:,j].mean(), recorded['family_mean_decline_pp'][f])
        checks[view] = {'answers':len(rows), 'H1_all_H2_strict_parser_and_noise_reproduced':True}
    close(targets['combined'], (targets['old']+targets['new'])/2)
    close(gains['combined'], (gains['old']+gains['new'])/2)
    close(gains['combined'][ix].mean(axis=1), (gains['old'][ix].mean(axis=1)+gains['new'][ix].mean(axis=1))/2)
    close(100*np.abs(targets['old'][:,0]-targets['new'][:,0]).mean(), result['old_new_target_mean_absolute_difference_pp'])

    runtime = read_json(ROOT / 'runtime.json')['sessions']
    assert all(s['clean_worker_exit'] for s in runtime)
    assert sum(s['new_published'] for s in runtime) == 1152
    for a,b in zip(runtime, runtime[1:]):
        assert a['saved_records'] == b['initial_records']
    assert runtime[0]['initial_records'] == 0 and runtime[-1]['saved_records'] == 1152
    memory_files = [p for s in runtime for p in (ROOT/s['session_dir']).glob('memory_*.json')]
    events = [e for p in memory_files for e in read_json(p)['events']]
    assert len(memory_files) == 1152
    assert all(e['rng_unchanged'] for e in events)
    before = max(e['before']['driver_bytes'] for e in events)/2**30
    after = max(e['after']['driver_bytes'] for e in events)/2**30
    assert after <= 12
    prefix = read_json(ROOT / 'first_four_check.json')
    assert hashlib.sha256((ROOT/'responses.jsonl').read_bytes()[:prefix['prefix_bytes']]).hexdigest() == prefix['prefix_sha256']
    lib.verify_history(ROOT)
    return {'passed':True, 'author':'Ruihan Sun', 'package_hash':package['package_hash'],
        'checks':checks, 'new_answers':1152, 'combined_answers':2304, 'independent_questions':36,
        'bootstrap_repetitions':10000, 'pooling_identities_passed':True,
        'protected_files_unchanged':len(read_json(ROOT/'protected_before.json')),
        'collection_sessions':len(runtime), 'all_worker_exits_clean':True,
        'memory_records':len(memory_files), 'cleanup_events':len(events), 'all_cleanup_rng_unchanged':True,
        'max_per_worker_driver_before_cleanup_gib':before, 'max_per_worker_driver_after_cleanup_gib':after,
        'original_H1_preserved':True, 'model_calls':0, 'refits':0, 'uploads':0,
        'new_human_review_attestation':False,
        'audit_script_sha256':file_digest(Path(__file__)),
        'results_sha256':file_digest(ROOT/'analysis/results.json'),
        'new_responses_sha256':file_digest(ROOT/'responses.jsonl')}


if __name__ == '__main__':
    if OUTPUT.exists():
        raise SystemExit('Preserve the existing verification receipt.')
    with BudgetSession(lib.LEDGER, 'analysis', 300, 'supplement-a-postrun: independent saved-data arithmetic and preservation audit'):
        verified = audit()
    verified['budget_after_audit'] = summary(lib.LEDGER)
    assert not verified['budget_after_audit']['active_reservations']
    assert not verified['budget_after_audit']['hard_cap_exceeded']
    prior = read_json(ROOT/'ledger_before.json')
    verified['supplement_charged_hours_including_audit'] = (verified['budget_after_audit']['charged_s']-sum(s['charged_s'] for s in prior['sessions']))/3600
    with OUTPUT.open('x') as stream:
        json.dump(verified, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(verified, indent=2, allow_nan=False))
