"""Supplement A offline checks. All generated outputs are explicit test fixtures."""
from collections import Counter
from copy import deepcopy
import builtins
import json
from pathlib import Path
import sys
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import pytest

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO/'scripts'))
import supplement_a_lib as L
import analyze_supplement_a as A
import run_supplement_a as R
from prompt_fragility.io import digest,read_json,read_jsonl,write_json
from prompt_fragility.stochastic_runner import collect
from prompt_fragility.execution_v2.budget import migrate,summary


@pytest.fixture(autouse=True)
def forbid_language_model_imports(monkeypatch):
    original=builtins.__import__
    def guarded(name,*args,**kwargs):
        if name.split('.')[0] in ('torch','transformers'):
            raise AssertionError('Offline checks must never import a language model runtime')
        return original(name,*args,**kwargs)
    monkeypatch.setattr(builtins,'__import__',guarded)


@pytest.fixture(scope='module')
def data():
    p=read_json(L.MAIN/'analysis/freeze_attempt_001/predictions.json')
    ids=p['H1']['source_ids'];pool=[x for x in read_jsonl(L.MAIN/'pool.jsonl') if x['source_id'] in ids]
    old=[x for x in read_jsonl(L.MAIN/'responses.jsonl') if x['source_id'] in ids and x['role']=='measurement']
    known=read_jsonl(L.MAIN/'schedule.jsonl')+read_jsonl(L.MAIN/'stability_schedule.jsonl')
    seeds={x['sample_seed']%2**32 for x in known};rid={x['record_id'] for x in known}
    c=L.make_config();schedule=L.build_schedule(pool,ids,c,seeds,rid)
    return c,p,pool,old,schedule,seeds,rid


class Fixture:
    def __init__(self):self.calls=0
    def infer(self,r,capture_features):
        assert not capture_features
        self.calls+=1
        text='Answer: '+('YES' if r['gold']=='NO' else 'NO')
        return {'response':text,'truncated':False,'elapsed_s':.01,'features':{},
            'generated_token_ids':[1,2],'input_tokens':3,'output_tokens':2,'observables':{},
            'token_alignment':None,'measurement_diagnostics':'not_collected_label_only_v2',
            'feature_costs':{'prompt_s':0.,'answer_s':0.,'confidence_s':0.,'overhead_s':0.}}


def test_schedule_counts_inputs_seeds_and_determinism(data):
    c,p,pool,old,schedule,seeds,rid=data
    assert len(schedule)==1152
    assert schedule==L.build_schedule(pool,p['H1']['source_ids'],c,seeds,rid)
    assert Counter(r['block'] for r in schedule)=={'C':576,'D':576}
    assert Counter(r['family'] for r in schedule)=={f:288 for f in ('original',*L.FAMILIES)}
    assert len({r['sample_seed']%2**32 for r in schedule})==1152
    assert not {r['sample_seed']%2**32 for r in schedule}&seeds
    assert not {r['record_id'] for r in schedule}&rid
    assert len(old)==1152
    with pytest.raises(ValueError,match='collision'):
        L.build_schedule(pool,p['H1']['source_ids'],c,seeds,rid|{schedule[0]['record_id']})
    alternate=L.build_schedule(pool,p['H1']['source_ids'],c,seeds|{schedule[0]['sample_seed']%2**32},rid)
    assert alternate[0]['sample_seed']!=schedule[0]['sample_seed']
    assert alternate[0]['record_id']==schedule[0]['record_id']


@pytest.mark.parametrize('field,value',[('temperature',0),('max_new_tokens',512),('batch_size',2),('dtype','float32')])
def test_model_changes_rejected(data,field,value):
    c=deepcopy(data[0]);c['model'][field]=value
    with pytest.raises(ValueError,match='settings'):L.validate_config(c)


@pytest.mark.parametrize('change',[{'role':'feature'},{'split':'train'},{'prompt':'Changed'},
    {'gold':'INVALID'},{'block':'E'}])
def test_schedule_mutations_rejected(data,change):
    c,p,pool,_,schedule,seeds,rid=data;schedule=deepcopy(schedule);schedule[0].update(change)
    with pytest.raises(ValueError):L.validate_schedule(schedule,pool,p['H1']['source_ids'],seeds,rid)


def test_saved_old_h1_reproduces_without_model_runtime(data):
    _,p,_,old,_,_,_=data
    result=A.check_old(old,p,read_json(L.MAIN/'analysis/results.json'))
    assert result['passed'] and result['H1']['paired_mse_improvement']==pytest.approx(-.002630853227322455)
    assert result['H1']['interval_95']==pytest.approx([-.007600433732456915,.002455809830852008])


def toy_rows(prefix,blocks):
    rows=[]
    for s in range(3):
        for block in blocks:
            for f in ('original',*L.FAMILIES):
                for k in range(4):
                    # Old target: [1, 0, -1]. New target: [0, 0, 0].
                    yes=(f=='original' if s==0 else f!='original' if s==2 else True) if prefix=='old' else True
                    readout={'correct':yes}
                    rows.append({'record_id':f'{prefix}_{s}_{block}_{f}_{k}','source_id':str(s),
                        'role':'measurement','block':block,'family':f,'correct':yes,'answer':'YES',
                        'truncated':False,'readouts':{'normalized_answer_v1':readout,'strict_final_v1':readout}})
    return rows


def toy_predictions():
    p={'source_ids':['0','1','2'],'baseline':[0.,0.,0.], 'augmented':[.5,0.,-.5],'baselines':{'constant':[0.,0.,0.]}}
    return {k:deepcopy(p) for k in ('H1',*[f'H2_{f}' for f in L.FAMILIES])}


def test_hand_computed_targets_gain_shared_bootstrap_and_h2():
    old=toy_rows('old',('A','B'));new=toy_rows('new',('C','D'));p=toy_predictions()
    result=A.compute(old,new,p)
    assert A.targets(old,p['H1']['source_ids'],8)[:,0]==pytest.approx([1,0,-1])
    assert result['views']['old']['H1']['paired_mse_improvement']==pytest.approx(.5)
    assert result['views']['new']['H1']['paired_mse_improvement']==pytest.approx(-1/6)
    assert result['views']['combined']['H1']['paired_mse_improvement']==pytest.approx(1/6)
    assert result['pooling_identities_passed']
    assert set(result['views']['combined']['H2'])==set(L.FAMILIES)
    assert result['views']['combined']['H2_joint']['mean_paired_mse_improvement']==pytest.approx(1/6)
    assert result['views']['combined']['H2_joint']['shared_group_resampling']
    assert result['views']['new']['measurement_diagnostics']['mean']['ratio'] is None
    assert result['views']['new']['measurement_diagnostics']['mean']['reason']=='zero_variance'


def test_missing_ambiguous_answers_count_as_errors_and_no_filtering():
    rows=toy_rows('new',('C','D'));ids=['0','1','2']
    r=next(r for r in rows if r['source_id']=='0' and r['family']=='original')
    r.update(answer=None,correct=False,truncated=True)
    for v in r['readouts'].values():v['correct']=False
    assert A.targets(rows,ids,8)[0,0]==pytest.approx(-1/8)
    assert A.count_answers(rows)['truncated']==1
    with pytest.raises(ValueError,match='Incomplete'):A.targets(rows[:-1],ids,8)
    with pytest.raises(ValueError,match='Duplicate'):A.targets(rows+[rows[0]],ids,8)


def test_strict_parser_view_and_error_decomposition():
    old=toy_rows('old',('A','B'));new=toy_rows('new',('C','D'))
    for r in new:
        r['readouts']['strict_final_v1']={'correct':r['family']=='original'}
    out=A.compute(old,new,toy_predictions())
    assert out['views']['new']['H1']['targets']==[0,0,0]
    assert out['views']['new']['strict_parser_H1']['targets']==[1,1,1]
    for view in out['views'].values():
        for d in view['error_decomposition_pp'].values():
            assert d['decline_pp']==pytest.approx(d['readable_wrong_increase_pp']+d['unreadable_increase_pp'])


def test_full_fixture_resume_preserves_failures_and_rejects_as_science(data,tmp_path):
    c,_,_,_,schedule,_,_=data;e=Fixture()
    collect(c,schedule,tmp_path,'m4',e,max_records=2,synthetic=True)
    prefix=(tmp_path/'responses.jsonl').read_bytes()
    collect(c,schedule,tmp_path,'m4',e,max_records=2,synthetic=True)
    assert e.calls==4 and (tmp_path/'responses.jsonl').read_bytes().startswith(prefix)
    collect(c,schedule,tmp_path,'m4',e,synthetic=True)
    assert e.calls==1152
    assert collect(c,schedule,tmp_path,'m4',e,synthetic=True)['new_records']==0
    rows=L.validated_rows(tmp_path,schedule,c,production=False)
    assert len(rows)==1152 and all(not r['correct'] for r in rows)
    with pytest.raises(ValueError,match='Synthetic'):L.validated_rows(tmp_path,schedule,c)


def test_ordered_pending_publish_and_partial_tail_preservation(data,tmp_path):
    c,_,_,_,schedule,_,_=data;e=Fixture();rows=[]
    for index in (1,0):
        collect(c,[schedule[index]],R.parallel.pending_folder(tmp_path,schedule[index]),'m4',e,synthetic=True)
        if index==1:
            assert R.parallel.publish_ready(R.adapter,tmp_path,schedule,c,rows,4,{1},production=False)==0
    assert R.parallel.publish_ready(R.adapter,tmp_path,schedule,c,rows,4,{0,1},production=False)==2
    original=(tmp_path/'responses.jsonl').read_bytes()
    assert R.parallel.publish_ready(R.adapter,tmp_path,schedule,c,rows,4,{0,1},production=False)==0
    assert (tmp_path/'responses.jsonl').read_bytes()==original
    with (tmp_path/'responses.jsonl').open('ab') as f:f.write(b'{"partial":')
    interrupted=(tmp_path/'responses.jsonl').read_bytes()
    assert len(L.validated_rows(tmp_path,schedule,c,repair=True,production=False))==2
    assert (tmp_path/'responses.jsonl').read_bytes()==original
    assert any(p.read_bytes()==interrupted for p in (tmp_path/'recovery').iterdir())
    changed=json.loads(original.splitlines()[0]);changed['response']='Tampered'
    bad=json.dumps(changed).encode()+b'\n'+original.splitlines(keepends=True)[1]+b'{"partial":'
    (tmp_path/'responses.jsonl').write_bytes(bad)
    with pytest.raises(ValueError,match='integrity'):L.validated_rows(tmp_path,schedule,c,repair=True,production=False)
    assert (tmp_path/'responses.jsonl').read_bytes()==bad


def test_authorization_and_worker_guard_fail_before_runtime_import(data,tmp_path):
    c,_,_,_,schedule,_,_=data;package={'package_hash':'frozen'}
    with patch.object(L,'inputs',return_value=(package,c,schedule)):
        with pytest.raises(ValueError,match='User confirmation'):R.run(tmp_path,2,True,'frozen')
        with pytest.raises(ValueError,match='budget wrapper'):R.model_worker(tmp_path,tmp_path,0,1e12,None)
        with pytest.raises(ValueError,match='budget wrapper'):R.coordinator(tmp_path,2,1e12,None,tmp_path)
    assert not (tmp_path/'responses.jsonl').exists()


@pytest.mark.parametrize('seconds',[0,239,3601,float('nan'),float('inf')])
def test_bounded_allowance(seconds):
    with pytest.raises(ValueError,match='bounded'):
        with R.collection_session(seconds):pass


def test_budget_preserves_history_reserve_and_charges_failed_work(tmp_path):
    old=tmp_path/'old.json';new=tmp_path/'new.json'
    write_json(old,{'schema_version':1,'project_cap_s':144000,'sessions':[
        {'status':'finished','charged_s':10548.009549125003,'category':'history'}]})
    migrate(old,new);before=deepcopy(read_json(new)['sessions'])
    with patch('prompt_fragility.execution_v2.budget.time.monotonic',side_effect=[10.,20.]):
        with pytest.raises(RuntimeError,match='fixture failure'):
            with R.collection_session(900,new):raise RuntimeError('fixture failure')
    after=read_json(new)
    assert after['sessions'][:len(before)]==before
    assert after['sessions'][-1]['charged_s']==10
    assert after['sessions'][-1]['outcome']=='failed'
    assert summary(new)['hard_cap_s']==65*3600
    assert summary(new)['scope_remaining_s']['analysis']==4*3600
    mocked={'scope_remaining_s':{'main':9000,'analysis':3600},'remaining_to_hard_cap_s':3800}
    with patch.object(R,'summary',return_value=mocked),pytest.raises(ValueError,match='Insufficient'):
        with R.collection_session(900,new):pass


def test_forecast_ignores_all_outcomes(tmp_path):
    sessions=[{'worker_wall_s':3600,'new_published':100,'accuracy':1.,'gain':1.}]
    write_json(tmp_path/'runtime.json',{'sessions':sessions})
    budget={'charged_s':38*3600}
    first=L.forecast(tmp_path,100,budget)
    sessions[0].update(accuracy=0.,gain=-1.);write_json(tmp_path/'runtime.json',{'sessions':sessions})
    assert first==L.forecast(tmp_path,100,budget)
    assert first['uses_outcomes'] is False
    assert not L.forecast(tmp_path,100,{'charged_s':64*3600})['within_hard_cap']


def test_real_analysis_refuses_partial_panel_before_any_output(data,tmp_path):
    c,_,_,_,schedule,_,_=data
    with patch.object(L,'inputs',return_value=({'package_hash':'f'},c,schedule)),patch.object(L,'validated_rows',return_value=[]):
        with pytest.raises(ValueError,match='Complete all'):A.analyze(tmp_path)
    assert not (tmp_path/'analysis').exists()


def test_packet_tamper_and_existing_prepare_directory_rejected(tmp_path):
    write_json(tmp_path/'package.json',{'package_hash':'invalid'})
    with pytest.raises(ValueError,match='identity'):L.inputs(tmp_path)
    with pytest.raises(ValueError,match='empty'):L.prepare(tmp_path)


def test_recovery_prefix_rejects_replaced_answers(tmp_path):
    (tmp_path/'responses.jsonl').write_bytes(b'first\nsecond\n')
    R.prefix_receipt(tmp_path,'first_two.json',2,'package')
    with (tmp_path/'responses.jsonl').open('ab') as f:f.write(b'third\nfourth\n')
    assert R.verify_prefix(tmp_path,'first_two.json','package')['saved_answers']==2
    (tmp_path/'responses.jsonl').write_bytes(b'wrong\nsecond\nthird\nfourth\n')
    with pytest.raises(ValueError,match='prefix'):R.verify_prefix(tmp_path,'first_two.json','package')


def test_completed_stage_is_noop_without_budget_or_model(data,tmp_path):
    c,_,_,_,schedule,_,_=data
    (tmp_path/'responses.jsonl').write_bytes(b'first\nsecond\n')
    R.prefix_receipt(tmp_path,'first_two.json',2,'package')
    with (tmp_path/'responses.jsonl').open('ab') as f:f.write(b'third\nfourth\n')
    with patch.object(L,'inputs',return_value=({'package_hash':'package'},c,schedule)), \
         patch.object(R,'authorization'),patch.object(L,'validated_rows',return_value=[{}]*4), \
         patch.object(R,'collection_session',side_effect=AssertionError('No budget or workers')):
        assert R.run_session(tmp_path,4,True,'package',900)['new_published']==0


def test_stage_and_preflight_gates(data,tmp_path):
    c,_,_,_,schedule,_,_=data
    with patch.object(L,'inputs',return_value=({'package_hash':'p'},c,schedule)),patch.object(R,'authorization'), \
         patch.object(L,'validated_rows',return_value=[]):
        with pytest.raises(ValueError,match='Only stages'):R.run_session(tmp_path,100,True,'p',900)
        with pytest.raises(FileNotFoundError):R.run_session(tmp_path,4,True,'p',900)
        with pytest.raises(FileNotFoundError):R.run_session(tmp_path,1152,True,'p',900)


def test_two_worker_coordinator_resume_cleanup_and_first_four(data,tmp_path,monkeypatch):
    c,_,_,_,schedule,_,_=data; package={'package_hash':'offline'}
    write_json(tmp_path/'runtime.json',{'sessions':[]})
    original=L.validated_rows; dispatched=[]; active={};e=Fixture()
    def fixture_rows(root,ss,cc,**kw):return original(root,ss,cc,**{**kw,'production':False})
    monkeypatch.setattr(L,'validated_rows',fixture_rows)
    monkeypatch.setattr(R,'adapter',SimpleNamespace(validated_rows=fixture_rows))
    monkeypatch.setattr(R,'child_inputs',lambda root,token:(package,c,schedule))
    monkeypatch.setattr(L,'inputs',lambda *args,**kwargs:(package,c,schedule))
    monkeypatch.setattr(R.time,'sleep',lambda seconds:None)
    class Child:
        def __init__(self,args,**kwargs):
            self.i=int(args[args.index('--index')+1]);self.folder=Path(args[args.index('--session-dir')+1])
            self.pid=100+self.i;self.returncode=None;self.stdin=self;self.closed=False;self.position=None
            R.atomic_json(self.folder/f'ready_{self.i}.json',{'pid':self.pid,'loading_warmup_s':0.})
        def write(self,text):self.buffer=text
        def flush(self):
            self.position=json.loads(self.buffer)['schedule_index'];self.ticks=3 if self.i==0 else 1
            active[self.i]=self.position;dispatched.append(self.position)
            assert len(active)<=2
        def poll(self):
            if self.position is not None:
                self.ticks-=1
                if self.ticks==0:
                    pos=self.position;record=schedule[pos]
                    collect(c,[record],R.parallel.pending_folder(tmp_path,record),'m4',e,synthetic=True)
                    R.atomic_json(self.folder/f'memory_{pos:04d}.json',{'events':[{'rng_unchanged':True,'after':{'driver_bytes':1}}]})
                    R.atomic_json(self.folder/f'done_{pos:04d}.json',{'status':'complete'})
                    del active[self.i];self.position=None
            return self.returncode
        def close(self):self.closed=True
        def wait(self,**kwargs):assert self.position is None;self.returncode=0;return 0
    monkeypatch.setattr(R.subprocess,'Popen',Child)
    for count,pid in ((2,1001),(4,1002)):
        folder=tmp_path/f'session_{count}';folder.mkdir()
        with patch.object(R.os,'getpid',return_value=pid):
            result=R.coordinator(tmp_path,count,R.time.monotonic()+1000,'offline',folder)
        assert result['saved_answers']==count
        if count==2:
            R.prefix_receipt(tmp_path,'first_two.json',2,'offline')
            first=(tmp_path/'responses.jsonl').read_bytes()
    assert sorted(dispatched)==[0,1,2,3] and e.calls==4
    assert (tmp_path/'responses.jsonl').read_bytes().startswith(first)
    assert R.check_first_four(tmp_path)['passed']
    assert not active
    # A failed resource check blocks the preflight, even with complete answers.
    memory=tmp_path/'session_4/memory_0003.json'
    write_json(memory,{'events':[{'rng_unchanged':False,'after':{'driver_bytes':1}}]})
    with pytest.raises(ValueError,match='memory/RNG'):R.check_first_four(tmp_path)


def test_full_analysis_figures_and_integrity_use_fixture_sandbox(data,tmp_path):
    c,p,_,old,schedule,_,_=data;e=Fixture()
    collect(c,schedule,tmp_path,'m4',e,synthetic=True)
    rows=L.validated_rows(tmp_path,schedule,c,production=False)
    # This sandbox tests reporting only; fixture flags remain true, and production
    # validation is replaced locally, never in the executable package.
    from prompt_fragility.io import write_jsonl
    write_jsonl(tmp_path/'old_measurements.jsonl',old)
    write_json(tmp_path/'predictions.json',p);write_json(tmp_path/'protected_before.json',{})
    with patch.object(L,'inputs',return_value=({'package_hash':'offline_fixture'},c,schedule)), \
         patch.object(L,'validated_rows',return_value=rows),patch.object(L,'verify_history'):
        got=A.analyze(tmp_path)
    result=read_json(tmp_path/'analysis/results.json')
    assert result['primary_view']=='combined' and result['refits']==0
    assert Path(got['report']).is_file()
    assert read_json(tmp_path/'analysis/INTEGRITY.json')['passed']
    assert (tmp_path/'analysis/paired_comparison.png').stat().st_size>1000
    assert (tmp_path/'analysis/family_changes.png').stat().st_size>1000
    assert all(r['synthetic'] for r in read_jsonl(tmp_path/'responses.jsonl'))
