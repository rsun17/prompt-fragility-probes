"""CPU fixtures only; no scientific data or pretrained model is used."""
from copy import deepcopy
import importlib.util
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from joblib.externals import cloudpickle

from prompt_fragility.stochastic_learning import fit_signed

HERE = Path(__file__).resolve().parent


@pytest.fixture(scope="module")
def module():
    spec=importlib.util.spec_from_file_location("analysis_workflow_test",HERE/"analysis_workflow.py")
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result)
    return result


def fixture(root):
    import sys
    test_dir=str(HERE.parents[1]/"tests")
    if test_dir not in sys.path:sys.path.insert(0,test_dir)
    from test_stochastic_workflow import learning_data
    c,rows,train,valid,test=learning_data(root)
    for t in train+valid+test:
        t['delta']=float(np.mean(list(t['family_delta'].values())))
        for b in ('A','B'):
            t['blocks'][b]['combined']=t['delta']
    return c,rows,train,valid,test


def test_nontraining_correctness_gold_and_measurements_are_redacted(module,tmp_path):
    _,rows,_,_,_=fixture(tmp_path)
    for r in rows:r.update(gold='YES',readouts={'future':1},future_panel_outcomes=[False]*12)
    out=module.feature_view(rows)
    assert all('gold' not in r and 'readouts' not in r and 'future_panel_outcomes' not in r for r in out)
    assert all(('correct' in r)==(r['split']=='train') for r in out)
    assert all(r['response']=='Answer: YES' for r in out)


def test_frozen_model_serialization_and_new_inputs_without_refit(module,tmp_path):
    c,rows,train,valid,test=fixture(tmp_path)
    bundle=module.attach_cache(fit_signed(c,module.feature_view(rows),train,valid,tmp_path))
    before=module.frozen_predictions(bundle)
    serialized=cloudpickle.dumps(bundle);loaded=cloudpickle.loads(serialized)
    assert module.frozen_predictions(loaded)==before
    extras=[]
    for source in [r for r in rows if r['split']=='test'][:2]:
        for j in (1,2):
            extra=deepcopy(source);extra.update(role='stability',record_id=source['record_id']+f'_extra_{j}')
            extras.append(extra)
    with patch('sklearn.linear_model.Ridge.fit',side_effect=AssertionError('No refitting permitted')):
        module.add_stability_inputs(loaded,extras,tmp_path,c['model']['layers'])
        assert module.frozen_predictions(loaded)==before
        scores=loaded['augmented'](loaded['stability_rows'])
        assert np.isfinite(scores).all() and len(scores)==4
    assert cloudpickle.dumps(bundle)==serialized
    with pytest.raises(ValueError,match='collision'):
        module.add_stability_inputs(loaded,extras,tmp_path,c['model']['layers'])


def test_test_labels_affect_evaluation_but_never_frozen_predictions(module,tmp_path):
    c,rows,train,valid,test=fixture(tmp_path)
    bundle=module.attach_cache(fit_signed(c,module.feature_view(rows),train,valid,tmp_path))
    predictions=module.frozen_predictions(bundle)
    first=module.paired_from_predictions(predictions,test,repetitions=100)
    changed=deepcopy(test)
    for t in changed:
        t['family_delta']={f:v+1 for f,v in t['family_delta'].items()}
    second=module.paired_from_predictions(predictions,changed,repetitions=100)
    assert first['baseline_predictions']==second['baseline_predictions']
    assert first['augmented_predictions']==second['augmented_predictions']
    assert first['baseline_mse']!=second['baseline_mse']
    assert module.frozen_predictions(bundle)==predictions
    with pytest.raises(ValueError,match='Whole held-out'):
        module.paired_from_predictions(predictions,test[:-1],repetitions=100)


def test_h2_shared_resamples_and_noisy_ratio_diagnostics(module,tmp_path):
    c,rows,train,valid,test=fixture(tmp_path)
    equal=np.tile(np.arange(4),(3,1))
    same=module.interval_of_differences(equal,seed=12,repetitions=100)
    single=module.interval_of_differences(equal[:1],seed=12,repetitions=100)
    assert same['interval_95']==single['interval_95']
    assert same['mean_paired_mse_improvement']==1.5
    stats=module.noise_uncertainty(test,seed=13,repetitions=100)
    assert set(stats)=={'combined','reorder','rename','template'}
    assert all(v['mean_absolute_A_B_difference']==0 for v in stats.values())
    assert all(v['role']=='descriptive_diagnostic_only' for v in stats.values())


def test_complete_analysis_path_on_explicit_synthetic_fixture(module,tmp_path):
    import sys
    from types import SimpleNamespace
    from prompt_fragility.io import read_json,write_json,write_jsonl,file_digest
    from prompt_fragility.generate import make_manifest
    from prompt_fragility.signed_main import validate_config,build_schedules
    from prompt_fragility.stochastic_runner import collect,load_rows
    test_dir=str(HERE.parents[1]/'tests')
    if test_dir not in sys.path:sys.path.insert(0,test_dir)
    from test_signed_main import Fixture
    c=validate_config(read_json(HERE.parents[1]/'configs/signed_main_120.json'))
    pool=make_manifest(c)
    schedule,stability=build_schedules(pool,c,[])
    root=tmp_path/'run';local=tmp_path/'local';local.mkdir()
    collect(c,schedule,root,'m4',Fixture(),synthetic=True,verify_measurements=False)
    write_jsonl(root/'pool.jsonl',pool)
    write_json(local/'PROGRAM_CHECKS.json',{'passed':True,'analysis_code_sha256':file_digest(HERE/'analysis_workflow.py')})
    write_json(local/'ANALYSIS_PROTOCOL.json',{'negative_control':{'seed':2026112207}})
    package={'package_hash':'offline-fixture-only'}
    def inputs(path,kind='main'):return package,c,schedule if kind=='main' else stability
    def verify_files(path,files):
        assert all(file_digest(Path(path)/name)==sha for name,sha in files.items())
    fake=SimpleNamespace(inputs=inputs,validated_rows=lambda path,s,config:load_rows(path,s,config),
                         verify_resume=lambda *args:None,verify_files=verify_files)
    original_estimate=module.estimate_targets
    def training_only(s,rows,m):
        assert not any(r['split']=='test' for r in s+rows)
        return original_estimate(s,rows,m)
    with patch.object(module,'LOCAL',local),patch.object(module,'driver',return_value=fake), \
         patch.object(module,'estimate_targets',side_effect=training_only):
        frozen=module.freeze(root)
        assert frozen['status']=='predictors_frozen'
    receipt=read_json(root/'analysis/predictions_frozen.json')
    assert receipt['test_outcomes_used_for_selection'] is False
    assert not (root/'stability/responses.jsonl').exists()
    model_sha=file_digest(root/'analysis'/receipt['models_file'])
    collect(c,stability,root/'stability','m4',Fixture(),synthetic=True,verify_measurements=False)
    with patch.object(module,'LOCAL',local),patch.object(module,'driver',return_value=fake), \
         patch('sklearn.linear_model.Ridge.fit',side_effect=AssertionError('No refitting during evaluation')):
        evaluated=module.evaluate(root)
    assert evaluated['status']=='analysis_complete'
    results=read_json(root/'analysis/results.json')
    assert results['H1']['groups']==36 and results['stability']['groups']==20
    assert results['answer_counts']['main']['answers']==3960
    assert results['answer_counts']['stability']['answers']==40
    assert file_digest(root/'analysis'/receipt['models_file'])==model_sha
    assert len(list((root/'analysis/figures').glob('*.pdf')))==3
