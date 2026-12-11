"""Offline coverage, preservation, recovery and budget checks; no pretrained inference."""
from copy import deepcopy
import hashlib
import importlib.util
from pathlib import Path
from unittest.mock import patch

import pytest

from prompt_fragility.io import read_json, read_jsonl, write_json
from prompt_fragility.stochastic_design import measurement_summary, validate_config
from prompt_fragility.stochastic_runner import collect
from prompt_fragility.execution_v2.budget import migrate

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def module():
    spec = importlib.util.spec_from_file_location('balanced_driver', REPO / 'scripts/run_balanced_pilot.py')
    result = importlib.util.module_from_spec(spec); spec.loader.exec_module(result)
    return result


@pytest.fixture(scope='module')
def setup(module):
    source = REPO / 'runs/stochastic_m4_2026-11-22'
    config = validate_config(read_json(source / 'config.json'))
    pool = read_jsonl(source / 'pool.jsonl'); old = read_jsonl(source / 'schedule.jsonl')
    selected, extra = module.build_plan(pool, old, config['measurement']['seed'])
    return config, pool, old, selected, extra


class Fixture:
    def infer(self, row, capture_features):
        from test_stochastic_workflow import Fixture as Old
        assert not capture_features
        value = Old().infer(row, False)
        value.update(observables={}, token_alignment=None,
                     measurement_diagnostics='not_collected_label_only_v2',
                     feature_costs={'prompt_s': 0., 'answer_s': 0., 'confidence_s': 0., 'overhead_s': 0.})
        return value


def inherited(tmp_path, setup):
    c, _, _, selected, extra = setup
    collect(c, selected, tmp_path, 'm4', Fixture(), synthetic=True, verify_measurements=False)
    raw = (tmp_path / 'responses.jsonl').read_bytes()
    spec = {'inherited_prefix_bytes': len(raw), 'inherited_prefix_sha256': hashlib.sha256(raw).hexdigest()}
    return c, selected + extra, spec, raw


def test_counts_coverage_independence_and_first_four_strata(setup):
    c, pool, old, selected, extra = setup
    assert len(selected) == 292 and len(extra) == 220
    from collections import Counter
    assert Counter(r['family'] for r in selected) == {'original': 128, 'reorder': 58, 'rename': 50, 'template': 56}
    assert Counter(r['family'] for r in extra) == {'reorder': 70, 'rename': 78, 'template': 72}
    assert len({(r['generation_mode'], r['gold']) for r in extra[:4]}) == 4
    new_seeds = [r['sample_seed'] for r in extra]
    old_seeds = {r['sample_seed'] for r in old}
    assert len(set(new_seeds)) == 220 and not old_seeds.intersection(new_seeds)
    assert not {s % 2**32 for s in old_seeds}.intersection(s % 2**32 for s in new_seeds)
    assert len({s % 2**32 for s in new_seeds}) == 220


def test_reuse_is_earliest_within_block_independent_of_outcomes(module, setup):
    c, pool, old, selected, extra = setup
    altered = deepcopy(old)
    for i, r in enumerate(altered):
        r.update(correct=bool(i % 2), response='ignored', elapsed_s=1e9-i)
    changed, additions = module.build_plan(pool, altered, c['measurement']['seed'])
    assert [r['record_id'] for r in changed] == [r['record_id'] for r in selected]
    assert additions == extra
    for row in selected:
        if row['family'] == 'original': continue
        first = next(r for r in old if r['role'] == 'measurement' and
                     all(r[k] == row[k] for k in ('structure_id', 'block', 'pool_record_id')))
        assert row['record_id'] == first['record_id']


def test_no_main_or_missing_variant_pool(module, setup):
    c, pool, old, _, _ = setup
    bad = deepcopy(pool); bad[0]['split'] = 'test'
    with pytest.raises(ValueError, match='main'): module.build_plan(bad, old, c['measurement']['seed'])
    with pytest.raises(ValueError, match='Four distinct'):
        module.build_plan(pool[:-1], old, c['measurement']['seed'])


def test_first_four_exit_recovery_adds_exactly_remaining_216(tmp_path, module, setup):
    c, schedule, spec, raw = inherited(tmp_path, setup)
    first = collect(c, schedule, tmp_path, 'm4', Fixture(), max_records=4,
                    synthetic=True, verify_measurements=False)
    assert first['new_records'] == 4
    prefix = (tmp_path / 'responses.jsonl').read_bytes()
    with (tmp_path / 'responses.jsonl').open('ab') as stream: stream.write(b'{"incomplete":')
    module.validated_rows(tmp_path, schedule, c, spec, repair=True, production=False)
    assert (tmp_path / 'responses.jsonl').read_bytes() == prefix
    final = collect(c, schedule, tmp_path, 'm4', Fixture(), synthetic=True, verify_measurements=False)
    assert final['new_records'] == 216 and final['stage_complete']
    rows = module.validated_rows(tmp_path, schedule, c, spec, production=False)
    assert len(rows) == 512 and (tmp_path / 'responses.jsonl').read_bytes().startswith(raw)
    assert measurement_summary(schedule, rows, 4)['independent_groups'] == 16
    assert collect(c, schedule, tmp_path, 'm4', Fixture(), synthetic=True, verify_measurements=False)['new_records'] == 0
    with pytest.raises(ValueError, match='Synthetic'):
        module.validated_rows(tmp_path, schedule, c, spec)


def test_incomplete_cannot_pass_and_corruption_not_repaired(tmp_path, module, setup):
    c, schedule, spec, raw = inherited(tmp_path, setup)
    rows = module.validated_rows(tmp_path, schedule, c, spec, production=False)
    with pytest.raises(ValueError, match='incomplete'): measurement_summary(schedule, rows, 4)
    p = tmp_path / 'responses.jsonl'; bad = raw.replace(b'Answer:', b'Changed', 1) + b'{"tail"'
    p.write_bytes(bad)
    with pytest.raises(ValueError, match='Inherited'):
        module.validated_rows(tmp_path, schedule, c, spec, repair=True, production=False)
    assert p.read_bytes() == bad


def test_approval_and_stage_guard_before_model(module, setup, tmp_path):
    c, _, _, selected, extra = setup
    spec = {'package_hash': 'fixed'}
    with patch.object(module, 'inputs', return_value=(spec, c, selected + extra)), \
            patch.object(module, 'LabelOnlyBackend', side_effect=AssertionError('No model load')):
        with pytest.raises(ValueError, match='Authorization'):
            module.run(tmp_path, False, 'fixed', 220, 1000)
        write_json(tmp_path / 'AUTHORIZATION.json', {'package_hash': 'fixed', 'additional_answers': 220,
                                                   'reused_answers': 292, 'local_inference_authorized': True})
        with pytest.raises(ValueError, match='Only first four'):
            module.run(tmp_path, True, 'fixed', 221, 1000)
        with patch.object(module, 'validated_rows', return_value=[None] * 292):
            with pytest.raises(ValueError, match='First-four'):
                module.run(tmp_path, True, 'fixed', 220, 1000)
        with pytest.raises(ValueError, match='budget wrapper'):
            module.worker(tmp_path, 1000, None, 4)


def test_three_hour_cap_carries_across_calibration_and_contingency(module, tmp_path):
    old, new = tmp_path/'old.json', tmp_path/'new.json'
    write_json(old, {'schema_version': 1, 'project_cap_s': 144000, 'sessions': []})
    migrate(old, new)
    with patch('prompt_fragility.execution_v2.budget.time.monotonic', side_effect=[10., 1010.]):
        with module.phase_session(1000, 'first', ledger=new) as session:
            assert session.scope == 'calibration'
    # Independently consume old calibration allocation without resetting phase use.
    from prompt_fragility.execution_v2.budget import BudgetSession
    with patch('prompt_fragility.execution_v2.budget.time.monotonic', side_effect=[2000., 13000.]):
        with BudgetSession(new, 'calibration', 11000, 'other completed calibration'): pass
    with patch('prompt_fragility.execution_v2.budget.time.monotonic', side_effect=[14000., 23800.]):
        with module.phase_session(20000, 'second', ledger=new) as session:
            assert session.scope == 'contingency' and session.allowance == 9800
    assert module.phase_spending(new) == 10800
    with pytest.raises(ValueError, match='exhausted'):
        with module.phase_session(1, 'third', ledger=new): pass


@pytest.mark.parametrize('value', [0, -1, float('inf'), float('nan')])
def test_invalid_phase_allowance_refused(module, value):
    with pytest.raises(ValueError, match='Positive finite'):
        with module.phase_session(value, 'invalid'): pass
