"""Portable packaging checks using saved inputs and synthetic engines only."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import numpy as np
import pytest
from prompt_fragility import inference, stochastic_runner
from prompt_fragility.io import digest, read_json, read_jsonl
from prompt_fragility.repro import collect as portable
from prompt_fragility.repro.replay import equivalent, verify_manifest

ROOT=Path(__file__).resolve().parents[1]


def test_explicit_model_opt_in_precedes_all_input_access(tmp_path):
    missing=tmp_path/'does_not_exist'
    with pytest.raises(ValueError,match='allow-model-calls'):
        portable.launch(missing,'main',4,3600,False)
    assert not missing.exists()


def test_prepare_reconstructs_fixed_inputs_and_preserves_existing_directory(tmp_path):
    out=tmp_path/'fresh';result=portable.prepare(ROOT,out)
    assert result['model_calls']==0 and result['responses']==0
    marker=read_json(out/'RUN.json')
    assert {k:len(read_jsonl(out/k/'schedule.jsonl')) for k in portable.KINDS}=={'main':3960,'stability':40,'supplement_a':1152}
    assert all(not (out/k/'responses.jsonl').exists() for k in portable.KINDS)
    before=(out/'RUN.json').read_bytes()
    with pytest.raises(FileExistsError):portable.prepare(ROOT,out)
    assert (out/'RUN.json').read_bytes()==before
    config=read_json(out/'main/config.json');config['model']['temperature']=0.9
    (out/'main/config.json').write_text(json.dumps(config))
    with pytest.raises(ValueError,match='changed'):portable.inputs(out,'main')


def test_serial_collection_recovers_only_incomplete_tail_and_never_duplicates_answers(tmp_path):
    config=read_json(ROOT/'data/main/config.json');schedule=read_jsonl(ROOT/'data/main/schedule.jsonl')[:4]
    engine=inference._FixtureBackend(config)
    stochastic_runner.collect(config,schedule,tmp_path,'m4',engine,max_records=2,synthetic=True,verify_measurements=False)
    prefix=(tmp_path/'responses.jsonl').read_bytes()
    with (tmp_path/'responses.jsonl').open('ab') as f:f.write(b'{"incomplete":')
    with pytest.raises(ValueError,match='Interrupted'):stochastic_runner.load_rows(tmp_path,schedule,config)
    result=stochastic_runner.collect(config,schedule,tmp_path,'m4',engine,synthetic=True,verify_measurements=False)
    assert result['saved_records']==4 and result['new_records']==2
    assert (tmp_path/'responses.jsonl').read_bytes().startswith(prefix)
    rows=stochastic_runner.load_rows(tmp_path,schedule,config)
    assert len({r['record_id'] for r in rows})==4 and all(r['synthetic'] for r in rows)
    result=stochastic_runner.collect(config,schedule,tmp_path,'m4',engine,synthetic=True,verify_measurements=False)
    assert result['new_records']==0
    # A complete but changed row must never be repaired as an interrupted tail.
    rows[0]['response']='tampered'
    (tmp_path/'responses.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    with pytest.raises(ValueError,match='hash'):stochastic_runner.load_rows(tmp_path,schedule,config,repair=True)


def test_total_budget_refuses_session_before_starting_a_child(tmp_path,monkeypatch):
    portable.prepare(ROOT,tmp_path/'fresh');out=tmp_path/'fresh'
    budget=read_json(out/'budget.json');budget['sessions']=[{'charged_s':233900,'status':'finished'}];portable.atomic(out/'budget.json',budget)
    def forbidden(*a,**k):pytest.fail('A subprocess must not start above the limit')
    monkeypatch.setattr(portable.subprocess,'run',forbidden)
    before=(out/'budget.json').read_bytes()
    with pytest.raises(ValueError,match='65-hour'):portable.launch(out,'main',4,3600,True)
    assert (out/'budget.json').read_bytes()==before


def test_worker_failure_keeps_historical_charge_and_records_new_spending(tmp_path,monkeypatch):
    portable.prepare(ROOT,tmp_path/'fresh');out=tmp_path/'fresh'
    budget=read_json(out/'budget.json');budget['sessions']=[{'charged_s':1234.,'status':'finished'}];portable.atomic(out/'budget.json',budget)
    def fail(*a,**k):
        state=read_json(out/'budget.json');assert state['sessions'][-1]['charged_s']==3600
        assert state['sessions'][-1]['status']=='reserved'
        raise subprocess.TimeoutExpired(cmd='synthetic child',timeout=3600)
    monkeypatch.setattr(portable.subprocess,'run',fail)
    with pytest.raises(subprocess.TimeoutExpired):portable.launch(out,'main',4,3600,True)
    state=read_json(out/'budget.json')
    assert state['sessions'][0]==budget['sessions'][0]
    assert state['sessions'][-1]['status']=='finished' and state['sessions'][-1]['charged_s']>0


def test_manifest_rejects_changed_and_unlisted_files(tmp_path):
    (tmp_path/'data').mkdir();p=tmp_path/'data/input.txt';p.write_text('fixed data')
    manifest={'files':{'data/input.txt':{'sha256':inference._file_digest(p),'bytes':p.stat().st_size}}}
    (tmp_path/'data/MANIFEST.json').write_text(json.dumps(manifest));assert verify_manifest(tmp_path)==1
    p.write_text('tampered')
    with pytest.raises(ValueError,match='Changed input'):verify_manifest(tmp_path)
    (tmp_path/'data/extra.txt').write_text('unlisted')
    with pytest.raises(ValueError,match='inventory'):verify_manifest(tmp_path)


def test_verification_patch_restored_after_an_exception():
    original=stochastic_runner.verify_direct
    with pytest.raises(RuntimeError):
        with portable.verification_context():
            assert stochastic_runner.verify_direct is not original
            raise RuntimeError('synthetic failure')
    assert stochastic_runner.verify_direct is original


def test_numeric_comparison_rejects_changed_conclusions():
    equivalent({'gain':-0.0026,'interval':[-.0076,.0025]},{'gain':-0.0026,'interval':[-.0076,.0025]})
    with pytest.raises(ValueError,match='Numeric mismatch'):
        equivalent({'gain':0.0026},{'gain':-0.0026})


def test_preserved_failed_feature_requires_matching_numerical_rechecks(tmp_path):
    import shutil
    from prompt_fragility.repro.replay import verify_technical_features
    rows=read_jsonl(ROOT/'data/main/responses.jsonl')
    failed=[r for r in rows if r.get('technical_check',{}).get('status')=='failed']
    assert len(failed)==1
    result=verify_technical_features(ROOT/'data/main',failed)
    assert result['resolved_by_unchanged_saved_evidence']==[failed[0]['record_id']]
    shutil.copytree(ROOT/'data/main/technical_checks',tmp_path/'technical_checks')
    path=tmp_path/'technical_checks/confidence_rechecks.json';receipt=read_json(path)
    receipt[failed[0]['record_id']]['incremental_replays'][0]['yes_probability']=0.12345
    path.write_text(json.dumps(receipt))
    resolution=read_json(tmp_path/'technical_checks/confidence_resolution.json')
    resolution['evidence_sha256']['confidence_rechecks.json']=inference._file_digest(path)
    (tmp_path/'technical_checks/confidence_resolution.json').write_text(json.dumps(resolution))
    with pytest.raises(ValueError,match='incremental rechecks'):verify_technical_features(tmp_path,failed)
