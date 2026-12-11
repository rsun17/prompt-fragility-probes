"""Offline scheduling, preservation and budget checks. No model is loaded."""
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from prompt_fragility.io import digest, read_json, read_jsonl, write_json, file_digest
from prompt_fragility.stochastic_runner import collect
from test_signed_main import Fixture

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]


def module(name,path=None):
    spec=importlib.util.spec_from_file_location('offline_'+name,path or HERE/(name+'.py'))
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


M=module('parallel_main_memory_v2');C=module('parallel_controller_memory_v2')
D=module('driver',REPO/'scripts/run_signed_main.py')


@pytest.fixture(scope='module')
def data():
    root=REPO/'runs/signed_main_120_2026-11-22'
    schedule=read_jsonl(root/'schedule.jsonl')
    labels=[r for r in schedule if r['role']=='measurement']
    features=[r for r in schedule if r['role']=='feature']
    return read_json(root/'config.json'),[labels[0],labels[1],features[0],labels[2],labels[3],features[1]]


def save(root,record,config):
    collect(config,[record],M.pending_folder(root,record),'m4',Fixture(),synthetic=True,verify_measurements=False)


def test_feature_barrier_and_two_label_slots(data):
    _,schedule=data
    assert M.next_dispatch(schedule,0,{},6)==(0,0)
    assert M.next_dispatch(schedule,1,{0:0},6)==(1,1)
    assert M.next_dispatch(schedule,2,{0:0,1:1},6) is None
    assert M.next_dispatch(schedule,2,{1:1},6) is None
    assert M.next_dispatch(schedule,2,{},6)==(0,2)
    assert M.next_dispatch(schedule,3,{0:2},6) is None
    assert M.next_dispatch(schedule,6,{},6) is None


def test_live_partial_file_is_never_read_repaired_or_published(data,tmp_path):
    config,schedule=data;folder=M.pending_folder(tmp_path,schedule[0]);folder.mkdir(parents=True)
    path=folder/'responses.jsonl';path.write_bytes(b'{"live_partial":')
    save(tmp_path,schedule[1],config);rows=[]
    with patch.object(M,'read_pending',side_effect=AssertionError('Do not inspect live journal')):
        assert M.publish_ready(D,tmp_path,schedule,config,rows,6,{1},production=False)==0
    assert path.read_bytes()==b'{"live_partial":' and not (tmp_path/'responses.jsonl').exists()


def test_out_of_order_rows_publish_once_and_preserve_original_bytes(data,tmp_path):
    config,schedule=data
    save(tmp_path,schedule[1],config);rows=[]
    assert M.publish_ready(D,tmp_path,schedule,config,rows,6,{1},production=False)==0
    save(tmp_path,schedule[0],config)
    assert M.publish_ready(D,tmp_path,schedule,config,rows,6,{0,1},production=False)==2
    prefix=(tmp_path/'responses.jsonl').read_bytes()
    ready=M.recover_pending(D,tmp_path,schedule,config,len(rows),6,production=False)
    assert not ready
    assert M.publish_ready(D,tmp_path,schedule,config,rows,6,{0,1},production=False)==0
    assert (tmp_path/'responses.jsonl').read_bytes()==prefix
    save(tmp_path,schedule[2],config)
    assert M.publish_ready(D,tmp_path,schedule,config,rows,6,{2},production=False)==1
    assert (tmp_path/'responses.jsonl').read_bytes().startswith(prefix)
    feature=rows[-1]
    assert file_digest(tmp_path/feature['feature_path'])==feature['feature_sha256']
    assert len(D.validated_rows(tmp_path,schedule,config,production=False))==3
    with pytest.raises(ValueError,match='Synthetic'):D.validated_rows(tmp_path,schedule,config)


def test_only_dead_partial_tail_is_repaired_and_corruption_stops(data,tmp_path):
    config,schedule=data;save(tmp_path,schedule[0],config)
    path=M.pending_folder(tmp_path,schedule[0])/'responses.jsonl';prefix=path.read_bytes()
    with path.open('ab') as f:f.write(b'{"dead_tail":')
    ready=M.recover_pending(D,tmp_path,schedule,config,0,6,production=False)
    assert ready=={0} and path.read_bytes()==prefix
    row=json.loads(prefix);row['response']='Tampered'
    path.write_text(json.dumps(row)+'\n')
    broken=path.read_bytes()
    with pytest.raises(ValueError,match='integrity'):
        M.recover_pending(D,tmp_path,schedule,config,0,6,production=False)
    assert path.read_bytes()==broken


def test_existing_feature_is_not_overwritten(data,tmp_path):
    config,original=data;schedule=[original[2]]
    save(tmp_path,schedule[0],config)
    row=M.read_pending(D,tmp_path,schedule[0],config,production=False)
    target=tmp_path/row['feature_path'];target.parent.mkdir(parents=True,exist_ok=True)
    target.write_bytes(b'preserved conflicting feature')
    with pytest.raises(ValueError,match='Existing main feature differs'):
        M.publish_ready(D,tmp_path,schedule,config,[],1,{0},production=False)
    assert target.read_bytes()==b'preserved conflicting feature'
    assert not (tmp_path/'responses.jsonl').exists()


def test_preflight_requires_exact_count_fresh_process_and_unchanged_prefix(data,tmp_path,monkeypatch):
    config,schedule=data
    auth={'activation_saved_answers':2,'activation_prefix_bytes':4,
          'activation_prefix_sha256':hashlib.sha256(b'old\n').hexdigest()}
    (tmp_path/'responses.jsonl').write_bytes(b'old\nnew\n')
    write_json(tmp_path/'runtime.json',{'sessions':[{'pid':-1}]})
    d=SimpleNamespace(validated_rows=lambda *args:[{}]*6)
    monkeypatch.setattr(M,'checked_inputs',lambda root:(d,{},config,schedule,auth))
    assert M.verify_preflight(tmp_path)['passed']
    d.validated_rows=lambda *args:[{}]*5
    with pytest.raises(ValueError,match='Exactly four'):M.verify_preflight(tmp_path)
    d.validated_rows=lambda *args:[{}]*6
    write_json(tmp_path/'runtime.json',{'sessions':[{'pid':M.os.getpid()}]})
    with pytest.raises(ValueError,match='Fresh check'):M.verify_preflight(tmp_path)
    (tmp_path/'responses.jsonl').write_bytes(b'bad\nnew\n')
    with pytest.raises(ValueError,match='Previously saved'):M.verify_preflight(tmp_path)


def test_budget_wrapping_required_before_model_load(tmp_path):
    with patch.object(M,'checked_inputs',side_effect=AssertionError('No input/model access')):
        with pytest.raises(ValueError,match='budget wrapper'):M.model_worker(tmp_path,tmp_path,0,1e12,None)
        with pytest.raises(ValueError,match='Authorized coordinator'):M.coordinator(tmp_path,4,1e12,None,tmp_path)


def test_authorization_is_bound_to_code_scope_and_saved_prefix(data,tmp_path):
    config,schedule=data;prep=tmp_path/'prep';prep.mkdir()
    write_json(prep/'PROGRAM_CHECKS.json',{'passed':True,'code_sha256':file_digest(Path(M.__file__)),'memory_guard_sha256':file_digest(HERE/'mps_cache_guard.py')})
    write_json(tmp_path/'PARALLEL_AUTHORIZATION.json',{'preserved_parent':True})
    raw=b'old saved bytes\n';(tmp_path/'responses.jsonl').write_bytes(raw)
    auth={'mode':'two_process_labels_serial_features_memory_v2','main_inference_authorized':True,
          'base_package_hash':'package','code_sha256':file_digest(Path(M.__file__)),
          'main_answers':3960,'uploads_authorized':False,'approval_reference':'Offline fixture only',
          'activation_prefix_bytes':len(raw),'activation_prefix_sha256':hashlib.sha256(raw).hexdigest(),
          'parent_authorization_sha256':file_digest(tmp_path/'PARALLEL_AUTHORIZATION.json'),
          'memory_guard_sha256':file_digest(HERE/'mps_cache_guard.py')}
    d=SimpleNamespace(inputs=lambda root:({'package_hash':'package'},config,schedule),
                      require_authorization=lambda *a:None,verify_resume=lambda *a:None)
    with patch.object(M,'driver',return_value=d),patch.object(M,'PREP',prep):
        with pytest.raises(FileNotFoundError):M.checked_inputs(tmp_path)
        for key,value in [('main_answers',4000),('uploads_authorized',True),('code_sha256','wrong'),
                          ('mode','parallel_features'),('approval_reference','')]:
            write_json(tmp_path/'PARALLEL_MEMORY_AUTHORIZATION.json',{**auth,key:value})
            with pytest.raises(ValueError,match='scope'):M.checked_inputs(tmp_path)
        write_json(tmp_path/'PARALLEL_MEMORY_AUTHORIZATION.json',auth)
        assert M.checked_inputs(tmp_path)[1]['package_hash']=='package'
        (tmp_path/'responses.jsonl').write_bytes(b'changed\n')
        with pytest.raises(ValueError,match='Pre-switch'):M.checked_inputs(tmp_path)


def test_forecast_uses_machine_wall_time_and_retains_analysis_reserve():
    schedule=[{'role':'measurement','family':'original'}]*100+[{'role':'feature'}]*4
    reference={'serial_seconds_by_kind':{'original':36.,'feature':50.},'serial_panel_seconds_per_answer':35.}
    status={'charged_s':10*3600,'scope_remaining_s':{'analysis':14400,'stability':3600},
            'hard_cap_s':65*3600,'planning_target_s':60*3600}
    sessions=[{'activity':'main_collection_parallel_memory_v2','status':'finished','charged_s':600,'newly_published_answers':20}]
    result=C.forecast(schedule,0,reference,status,sessions)
    assert result['reserved_analysis_stability_s']==18000 and result['within_hard_cap']
    assert result['remaining_collection_point_s']==3200
    assert C.forecast(schedule,0,reference,status,[{**sessions[0],'charged_s':6000}])['remaining_collection_point_s']==31200
    assert not C.forecast(schedule,0,reference,{**status,'charged_s':64*3600},sessions)['within_hard_cap']


def test_short_process_lifetimes_and_bounded_four_answer_check(tmp_path,monkeypatch):
    calls=[]
    base=SimpleNamespace(RUN=tmp_path,LEDGER=tmp_path/'ledger',PYTHON='fixture-python',REPO=tmp_path,
                         environment=lambda:{},update=lambda *a,**k:None)
    monkeypatch.setattr(C,'summary',lambda path:{})
    monkeypatch.setattr(C.subprocess,'run',lambda cmd,**kw:(calls.append(cmd) or SimpleNamespace(returncode=0)))
    C.launch(base,M,False);C.launch(base,M,True)
    assert calls[0][calls[0].index('--session-seconds')+1]=='900'
    assert calls[1][calls[1].index('--session-seconds')+1]=='600'
    assert '--first-four' not in calls[0] and '--first-four' in calls[1]


def test_coordinator_out_of_order_recovery_and_feature_isolation(data,tmp_path,monkeypatch):
    config,schedule=data
    # A previous process saved the second row but crashed before ordered publication.
    save(tmp_path,schedule[1],config)
    session=tmp_path/'session';session.mkdir()
    package={'package_hash':'offline'}
    write_json(tmp_path/'reference_runtime.json',{'environment':{}})
    write_json(tmp_path/'runtime.json',{'environment':{},'package_hash':'offline',
               'schedule_hash':digest(schedule),'kind':'main','sessions':[]})
    d=SimpleNamespace(validated_rows=lambda root,s,c,**kw:D.validated_rows(root,s,c,**{**kw,'production':False}))
    monkeypatch.setattr(M,'checked_inputs',lambda root:(d,package,config,schedule,{}))
    monkeypatch.setenv('FRAGILITY_PARALLEL_MAIN_TOKEN','fixture')
    monkeypatch.setattr(M.time,'sleep',lambda s:None)
    active={};dispatch=[]

    class Child:
        def __init__(self,args,**kwargs):
            self.index=int(args[args.index('--index')+1]);self.pid=1000+self.index
            self.stdin=self;self.closed=False;self.position=None;self.buffer='';self.ticks=0
            M.atomic_json(session/f'ready_{self.index}.json',{'pid':self.pid,'loading_warmup_s':0.})
        def write(self,text):self.buffer+=text
        def flush(self):
            position=json.loads(self.buffer)['schedule_index'];self.buffer=''
            assert self.position is None
            if schedule[position]['role']!='measurement':assert not active
            if active:assert all(schedule[i]['role']=='measurement' for i in [position,*active.values()])
            self.position=position;active[self.index]=position;self.ticks=3 if self.index==0 else 1
            dispatch.append(position)
        def poll(self):
            if self.position is not None:
                self.ticks-=1
                if self.ticks==0:
                    position=self.position;save(tmp_path,schedule[position],config)
                    M.atomic_json(session/f'done_{position:04d}.json',{'status':'complete','schedule_index':position})
                    del active[self.index];self.position=None
            return None
        def close(self):self.closed=True
        def wait(self,**kwargs):assert self.position is None;return 0

    monkeypatch.setattr(M.subprocess,'Popen',Child)
    result=M.coordinator(tmp_path,6,M.time.monotonic()+1000,'fixture',session)
    assert result['saved_answers']==6 and sorted(dispatch)==[0,2,3,4,5]
    rows=D.validated_rows(tmp_path,schedule,config,production=False)
    assert [r['record_id'] for r in rows]==[r['record_id'] for r in schedule]
    prefix=(tmp_path/'responses.jsonl').read_bytes()
    result=M.coordinator(tmp_path,6,M.time.monotonic()+1000,'fixture',session)
    assert result['new_published']==0 and (tmp_path/'responses.jsonl').read_bytes()==prefix
