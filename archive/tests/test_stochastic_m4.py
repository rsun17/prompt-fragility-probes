"""Offline extension tests: no pretrained model or MPS answers."""
import importlib.util
import hashlib
import math
from pathlib import Path
from unittest.mock import patch

import pytest

from prompt_fragility.generate import make_manifest
from prompt_fragility.io import read_json,write_json,file_digest
from prompt_fragility.stochastic_design import select_calibration,validate_config,measurement_summary
from prompt_fragility.stochastic_runner import collect

REPO=Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def module():
    spec=importlib.util.spec_from_file_location('m4_driver',REPO/'scripts/run_stochastic_m4.py')
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result)
    return result


@pytest.fixture(scope='module')
def setup(module):
    c=validate_config(read_json(REPO/'configs/stochastic_pilot.json'))
    pool=make_manifest({'dataset':{'candidates':32,'max_atoms':8,'seed':20261121,'phase':'pilot',
                                   'variants_per_family':4,'split_ratios':[.5,.2,.3]}})
    return c,module.fixed_schedule(select_calibration(pool,16),c['measurement']['seed'])


class Fixture:
    def infer(self,row,capture_features):
        from test_stochastic_workflow import Fixture as Old
        result=Old().infer(row,capture_features)
        if row['level']==4:
            assert not capture_features
            result.update(observables={},token_alignment=None,
                measurement_diagnostics='not_collected_label_only_v2',
                feature_costs={'prompt_s':0.,'answer_s':0.,'confidence_s':0.,'overhead_s':0.})
        return result


def inherited(tmp_path,setup):
    c,schedule=setup
    collect(c,schedule,tmp_path,'m2',Fixture(),deadline=math.inf,synthetic=True,verify_measurements=False)
    raw=(tmp_path/'responses.jsonl').read_bytes()
    spec={'inherited_prefix_bytes':len(raw),'inherited_prefix_sha256':hashlib.sha256(raw).hexdigest()}
    return c,schedule,spec,raw


def test_frozen_schedule_extends_only_m4_balanced_and_unique(setup):
    c,s=setup
    assert len(s)==536 and len(s[280:])==256
    assert all(r['level']==4 and r['role']=='measurement' for r in s[280:])
    seeds=[r['sample_seed'] for r in s if r['role']!='repeat_check']
    assert len(seeds)==len(set(seeds))
    assert {r['structure_id'] for r in s[:280]}=={r['structure_id'] for r in s[280:]}


def test_append_resume_exact_256_no_new_features_old_prefix_untouched(tmp_path,setup,module):
    c,s,spec,raw=inherited(tmp_path,setup)
    old_features={p:file_digest(p) for p in (tmp_path/'features').glob('*')}
    first=collect(c,s,tmp_path,'m4',Fixture(),synthetic=True,verify_measurements=False,max_records=7)
    assert first['new_records']==7
    with (tmp_path/'responses.jsonl').open('ab') as f:f.write(b'{"partial":')
    module.validated_rows(tmp_path,s,c,spec,repair=True,production=False)
    last=collect(c,s,tmp_path,'m4',Fixture(),synthetic=True,verify_measurements=False)
    rows=module.validated_rows(tmp_path,s,c,spec,production=False)
    assert last['new_records']==249 and last['stage_complete']
    assert (tmp_path/'responses.jsonl').read_bytes().startswith(raw)
    assert len(rows)==536 and len([r for r in rows if r['role']=='measurement'])==512
    assert all(file_digest(p)==sha for p,sha in old_features.items())
    assert len(list((tmp_path/'features').glob('*')))==len(old_features)
    assert collect(c,s,tmp_path,'m4',Fixture(),synthetic=True,verify_measurements=False)['new_records']==0
    assert measurement_summary(s,rows,4)['independent_groups']==16
    with pytest.raises(ValueError,match='Synthetic'):
        module.validated_rows(tmp_path,s,c,spec)


def test_inherited_bytes_change_refused_before_tail_repair(tmp_path,setup,module):
    c,s,spec,raw=inherited(tmp_path,setup)
    path=tmp_path/'responses.jsonl';bad=raw.replace(b'Answer:',b'Changed',1)+b'{"tail"'
    path.write_bytes(bad)
    with pytest.raises(ValueError,match='prefix changed'):
        module.validated_rows(tmp_path,s,c,spec,repair=True,production=False)
    assert path.read_bytes()==bad


def test_engineering_records_cannot_be_added_as_calibration_labels(tmp_path,setup,module):
    from prompt_fragility.io import digest,write_jsonl
    c,s,spec,raw=inherited(tmp_path,setup)
    collect(c,s,tmp_path,'m4',Fixture(),synthetic=True,verify_measurements=False,max_records=1)
    rows=module.validated_rows(tmp_path,s,c,spec,production=False)
    rows[-1]['validation_only']=True
    rows[-1]['row_hash']=digest({k:v for k,v in rows[-1].items() if k!='row_hash'})
    # Preserve the exact inherited bytes, including their original serialization.
    from prompt_fragility.inference import _json_bytes
    (tmp_path/'responses.jsonl').write_bytes(raw+_json_bytes(rows[-1])+b'\n')
    with pytest.raises(ValueError,match='validation data'):
        module.validated_rows(tmp_path,s,c,spec,production=False)


def test_quality_gate_requires_all_512_measurement_answers(tmp_path,setup,module):
    c,s,spec,raw=inherited(tmp_path,setup)
    with pytest.raises(ValueError,match='incomplete'):
        measurement_summary(s,module.validated_rows(tmp_path,s,c,spec,production=False),4)


def test_approval_rejection_before_model_loading(tmp_path,setup,module):
    c,s=setup
    with patch.object(module,'inputs',return_value=({'package_hash':'fixed'},c,s)), \
            patch.object(module,'LabelOnlyBackend',side_effect=AssertionError('must not load model')):
        with pytest.raises(ValueError,match='authorization'):
            module.run(tmp_path,False,'fixed',1000)
        write_json(tmp_path/'AUTHORIZATION.json',{'package_hash':'fixed','additional_answers':256,'local_inference_authorized':True})
        with pytest.raises(ValueError,match='authorization'):
            module.run(tmp_path,True,'other',1000)
        with pytest.raises(ValueError,match='authorized budget wrapper'):
            module.worker(tmp_path,math.inf,None)


@pytest.mark.parametrize('as_list',[True,False])
def test_old_and_new_manifest_formats_detect_changes(tmp_path,module,as_list):
    p=tmp_path/'saved.txt';p.write_text('preserved')
    sha=file_digest(p)
    files=[{'path':'saved.txt','sha256':sha,'bytes':9}] if as_list else {'saved.txt':sha}
    module.verify_files(tmp_path,files)
    p.write_text('changed')
    with pytest.raises(ValueError,match='file changed'):
        module.verify_files(tmp_path,files)
