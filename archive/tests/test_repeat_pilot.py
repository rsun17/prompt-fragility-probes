"""Checks that the stability comparison catches real changes and protects saved data."""
from copy import deepcopy
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location('repeat_check', Path('scripts/check_repeat_pilot.py'))
repeat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(repeat)


def sample_row():
    values = {k:None for k in ('record_id','source_id','structure_id','prompt','gold','response',
        'generated_token_ids','answer','correct','error_type','truncated','readouts','token_alignment',
        'input_tokens','output_tokens','answer_readout','selected_for_panel')}
    values.update(response='Reasoning.\nAnswer: YES', answer='YES', correct=True,
        generated_token_ids=[1,2,3], token_alignment={'answer_feature_absolute_index':9},
        observables={'yes_probability':.8, 'answer_logprob':-.2})
    return values


def test_full_text_change_fails_even_with_same_correct_answer():
    a=sample_row(); b=deepcopy(a)
    assert repeat.compare_rows(a,b)['passed']
    b['response']='Different reasoning.\nAnswer: YES'
    assert not repeat.compare_rows(a,b)['passed']
    b=deepcopy(a); b['generated_token_ids']=[1,2,4]
    assert not repeat.compare_rows(a,b)['passed']
    b=deepcopy(a); b['token_alignment']['answer_feature_absolute_index']=10
    assert not repeat.compare_rows(a,b)['passed']


def test_numeric_gate_is_fixed_and_raw_exactness_is_not_rounded_away():
    good=repeat.numeric_difference([1.,0.],[1.0005,.0005])
    assert good['passed'] and not good['exact']
    assert not repeat.numeric_difference([1.,0.],[1.,.01])['passed']
    tiny=repeat.numeric_difference([.5],[.5+1e-10])
    assert tiny['passed'] and not tiny['exact'] and tiny['max_absolute_difference']>0
    assert repeat.numeric_difference([1.,2.],[1.,2.])['exact']


@pytest.mark.parametrize('right', [[np.nan,2.],[np.inf,2.],[1.]])
def test_bad_numeric_data_cannot_pass(right):
    assert not repeat.numeric_difference([1.,2.],right)['passed']


def test_reopening_requires_unchanged_saved_prefix_and_feature_files(tmp_path):
    prefix=b'{"record":1}\n{"record":2}\n'
    (tmp_path/'responses.jsonl').write_bytes(prefix)
    (tmp_path/'feature.npz').write_bytes(b'saved values')
    receipt={'prefix_bytes':len(prefix),'prefix_sha256':hashlib.sha256(prefix).hexdigest(),
             'feature_hashes':{'feature.npz':hashlib.sha256(b'saved values').hexdigest()}}
    repeat.verify_pause_prefix(tmp_path,receipt)
    (tmp_path/'responses.jsonl').write_bytes(prefix+b'{"record":3}\n')
    repeat.verify_pause_prefix(tmp_path,receipt)
    (tmp_path/'responses.jsonl').write_bytes(prefix.replace(b'1',b'9')+b'{"record":3}\n')
    with pytest.raises(ValueError,match='prefix changed'):
        repeat.verify_pause_prefix(tmp_path,receipt)
    (tmp_path/'responses.jsonl').write_bytes(prefix)
    (tmp_path/'feature.npz').write_bytes(b'changed values')
    with pytest.raises(ValueError,match='feature file changed'):
        repeat.verify_pause_prefix(tmp_path,receipt)


def test_only_declared_counts_are_allowed(tmp_path):
    for tag,total in [('fresh_a',2),('fresh_b',5),('resumed',3),('resumed',20)]:
        with pytest.raises(ValueError,match='two full runs'):
            repeat.run(tmp_path,tag,total)
