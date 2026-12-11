"""Two label workers, serial features, and one ordered durable main-study writer."""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

from prompt_fragility import inference as legacy
from prompt_fragility.io import digest, file_digest, read_json, read_jsonl, write_json
from prompt_fragility.execution_v2.budget import bounded_child, summary
from prompt_fragility.stochastic_runner import collect

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
RUN=REPO/"runs/signed_main_120_2026-11-22"
PREP=REPO/"runs/parallel_memory_preparation_2026-11-22"
LEDGER=REPO/"private_validation/study_budget_v2.json"


def driver():
    spec=importlib.util.spec_from_file_location("signed_parallel_driver",REPO/"scripts/run_signed_main.py")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+f".{os.getpid()}.tmp")
    with temp.open("w") as f:
        json.dump(value,f,sort_keys=True,allow_nan=False);f.write("\n");f.flush();os.fsync(f.fileno())
    os.replace(temp,path)


def checked_inputs(root):
    d=driver();package,config,schedule=d.inputs(root)
    checks=read_json(PREP/"PROGRAM_CHECKS.json")
    if not checks["passed"] or checks["code_sha256"]!=file_digest(Path(__file__)):
        raise ValueError("Parallel collector code must match its offline checks")
    if checks["memory_guard_sha256"]!=file_digest(HERE/"mps_cache_guard.py"):
        raise ValueError("Memory guard differs from checked implementation")
    auth=read_json(Path(root)/"PARALLEL_MEMORY_AUTHORIZATION.json")
    if (auth.get("mode")!="two_process_labels_serial_features_memory_v2"
            or auth.get("main_inference_authorized") is not True
            or auth.get("base_package_hash")!=package["package_hash"]
            or auth.get("code_sha256")!=file_digest(Path(__file__))
            or auth.get("main_answers")!=3960 or auth.get("uploads_authorized") is not False
            or not auth.get("approval_reference")):
        raise ValueError("Parallel execution scope is not authorized")
    if (auth["parent_authorization_sha256"]!=file_digest(Path(root)/"PARALLEL_AUTHORIZATION.json")
            or auth["memory_guard_sha256"]!=checks["memory_guard_sha256"]):
        raise ValueError("Memory repair provenance changed")
    d.require_authorization(root,package["package_hash"],"main",True)
    d.verify_resume(root,package["package_hash"])
    raw=(Path(root)/"responses.jsonl").read_bytes()
    if hashlib.sha256(raw[:auth["activation_prefix_bytes"]]).hexdigest()!=auth["activation_prefix_sha256"]:
        raise ValueError("Pre-switch main responses changed")
    return d,package,config,schedule,auth


def pending_folder(root,record):
    return Path(root)/"parallel_execution/pending"/record["record_id"]


def read_pending(d,root,record,config,*,production=True,repair=False):
    folder=pending_folder(root,record)
    if not (folder/"responses.jsonl").exists():return None
    rows=d.validated_rows(folder,[record],config,repair=repair,production=production)
    if len(rows)>1:raise ValueError("More than one saved answer for a scheduled identity")
    return rows[0] if rows else None


def recover_pending(d,root,schedule,config,start,through,*,production=True):
    """Called before workers exist. Preserve complete rows; repair only dead tails."""
    ready=set()
    for index in range(start,through):
        if read_pending(d,root,schedule[index],config,production=production,repair=True) is not None:
            ready.add(index)
    return ready


def publish_ready(d,root,schedule,config,rows,through,ready,*,production=True):
    """Publish only the contiguous scheduled prefix; no response is regenerated."""
    root=Path(root);added=0
    while len(rows)<through:
        # Never inspect a live worker's journal, even if it already has bytes.
        if len(rows) not in ready:break
        record=schedule[len(rows)];row=read_pending(d,root,record,config,production=production)
        if row is None:raise ValueError("Completed worker did not save its answer")
        if row.get("feature_path"):
            source=pending_folder(root,record)/row["feature_path"];dest=root/row["feature_path"]
            dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists():
                if file_digest(dest)!=row["feature_sha256"]:raise ValueError("Existing main feature differs")
            else:
                temporary=dest.with_name(dest.name+".pending")
                shutil.copyfile(source,temporary)
                with temporary.open("rb") as f:os.fsync(f.fileno())
                if file_digest(temporary)!=row["feature_sha256"]:raise ValueError("Feature transfer failed")
                os.replace(temporary,dest)
        with (root/"responses.jsonl").open("ab") as stream:
            stream.write(legacy._json_bytes(row)+b"\n");stream.flush();os.fsync(stream.fileno())
        receipt={"record_id":row["record_id"],"row_hash":row["row_hash"],"schedule_index":len(rows),
            "mode":"serial_feature" if row["role"]!="measurement" else "two_process_label",
            "source":str(pending_folder(root,record).relative_to(root))}
        atomic_json(root/"parallel_execution/published"/(row["record_id"]+".json"),receipt)
        rows.append(row);added+=1
    return added


def next_dispatch(schedule,next_index,busy,through):
    """A feature response runs alone; label responses may occupy both workers."""
    if next_index>=through or len(busy)==2:return None
    if any(schedule[index]["role"]!="measurement" for index in busy.values()):return None
    record=schedule[next_index]
    if record["role"]!="measurement":
        return (0,next_index) if not busy else None
    free=next(worker for worker in (0,1) if worker not in busy)
    return free,next_index


def model_worker(root,session_dir,index,deadline,token):
    if not token or token!=os.environ.get("FRAGILITY_PARALLEL_MAIN_TOKEN"):
        raise ValueError("Authorized budget wrapper required before model loading")
    d,_,config,schedule,_=checked_inputs(root)
    from prompt_fragility.execution_v2.backend import LabelOnlyBackend
    from mps_cache_guard import CacheGuard
    import torch
    torch.use_deterministic_algorithms(False)
    reference=read_json(Path(root)/"reference_runtime.json")
    if legacy._environment("hf","mps")!=reference["environment"]:raise ValueError("Runtime environment changed")
    started=time.monotonic();engine=LabelOnlyBackend(config);engine.deadline=deadline
    if engine.fingerprint!=reference["backend_fingerprint"]:raise ValueError("Backend identity changed")
    engine.warmup()
    guard=CacheGuard(torch);guard.release("warmup")
    session_dir=Path(session_dir)
    atomic_json(session_dir/f"ready_{index}.json",{"pid":os.getpid(),"loading_warmup_s":time.monotonic()-started})
    with d.main_verification_context(root),guard.hooked(engine.model):
        for line in sys.stdin:
            request=json.loads(line);position=request["schedule_index"];record=schedule[position]
            signal_path=session_dir/f"done_{position:04d}.json"
            try:
                guard.events=[];guard.checks=0
                result=collect(config,[record],pending_folder(root,record),"m4",engine,
                               deadline=deadline,max_records=1)
                row=read_pending(d,root,record,config)
                guard.release("after_answer")
                atomic_json(session_dir/f"memory_{position:04d}.json",{"schedule_index":position,
                    "worker":index,"events":guard.events,"generation_memory_checks":guard.checks})
                atomic_json(signal_path,{"status":"complete" if row else "budget_interrupted",
                    "schedule_index":position,"record_id":record["record_id"],"worker":index,
                    "new_records":result["new_records"]})
                if row is None:return
            except TimeoutError:
                atomic_json(signal_path,{"status":"budget_interrupted","schedule_index":position,
                                         "worker":index});return
            except BaseException as exc:
                atomic_json(session_dir/f"memory_{position:04d}.json",{"schedule_index":position,
                    "worker":index,"events":guard.events,"generation_memory_checks":guard.checks,"failed":True})
                atomic_json(signal_path,{"status":"failed","schedule_index":position,
                    "worker":index,"error":type(exc).__name__+": "+str(exc)})
                raise


def coordinator(root,through,deadline,token,session_dir):
    if not token or token!=os.environ.get("FRAGILITY_PARALLEL_MAIN_TOKEN"):
        raise ValueError("Authorized coordinator required")
    root=Path(root);session_dir=Path(session_dir)
    d,package,config,schedule,_=checked_inputs(root)
    rows=d.validated_rows(root,schedule,config,repair=True);initial=len(rows)
    ready=recover_pending(d,root,schedule,config,initial,through)
    publish_ready(d,root,schedule,config,rows,through,ready)
    if len(rows)==through:return {"saved_answers":len(rows),"new_published":len(rows)-initial}
    children=[];streams=[];busy={};next_index=len(rows);stop_dispatch=False
    started=time.monotonic()
    runtime=read_json(root/"runtime.json")
    reference=read_json(root/"reference_runtime.json")
    identity={"environment":reference["environment"],"package_hash":package["package_hash"],
              "schedule_hash":digest(schedule),"kind":"main"}
    if any(runtime.get(k)!=v for k,v in identity.items()):raise ValueError("Resume runtime identity changed")
    entry={"pid":os.getpid(),"mode":"two_process_labels_serial_features_memory_v2","initial_records":initial,
           "through":through,"session_dir":str(session_dir.relative_to(root))}
    runtime["sessions"].append(entry);atomic_json(root/"runtime.json",runtime)
    try:
        for worker_index in (0,1):
            stream=(session_dir/f"worker_{worker_index}.log").open("x");streams.append(stream)
            # Inherit this coordinator's process group so the existing outer
            # watchdog can terminate all model workers together.
            child=subprocess.Popen([sys.executable,"-B",str(Path(__file__)),"model-worker","--root",str(root),
                "--session-dir",str(session_dir),"--index",str(worker_index),"--deadline",str(deadline),
                "--token",token],cwd=REPO,stdin=subprocess.PIPE,text=True,bufsize=1,
                stdout=stream,stderr=subprocess.STDOUT)
            children.append(child)
        while not all((session_dir/f"ready_{i}.json").exists() for i in (0,1)):
            if time.monotonic()+180>=deadline:raise TimeoutError("Parallel model loading exhausted allowance")
            if any(c.poll() is not None for c in children):raise RuntimeError("Worker failed before readiness")
            time.sleep(.05)
        entry["workers"]=[read_json(session_dir/f"ready_{i}.json") for i in (0,1)]
        while len(rows)<through:
            for worker_index,position in list(busy.items()):
                done=session_dir/f"done_{position:04d}.json"
                if done.exists():
                    outcome=read_json(done)
                    if outcome["status"]=="failed":raise RuntimeError(outcome["error"])
                    if outcome["status"]=="budget_interrupted":stop_dispatch=True
                    elif outcome["status"]=="complete":ready.add(position)
                    else:raise ValueError("Unknown worker completion status")
                    del busy[worker_index]
                elif children[worker_index].poll() is not None:
                    raise RuntimeError("Model worker exited before saving a task result")
            publish_ready(d,root,schedule,config,rows,through,ready)
            if time.monotonic()+180>=deadline or (root/"STOP_REQUESTED").exists():stop_dispatch=True
            if not stop_dispatch:
                while next_index<through:
                    if next_index in ready:
                        next_index+=1;continue
                    assignment=next_dispatch(schedule,next_index,busy,through)
                    if assignment is None:break
                    worker_index,position=assignment
                    children[worker_index].stdin.write(json.dumps({"schedule_index":position})+"\n")
                    children[worker_index].stdin.flush();busy[worker_index]=position;next_index+=1
            if (stop_dispatch or next_index>=through) and not busy:break
            time.sleep(.05)
        publish_ready(d,root,schedule,config,rows,through,ready)
        result={"saved_answers":len(rows),"new_published":len(rows)-initial,
                "through":through,"stopped_at_budget_margin":stop_dispatch}
        atomic_json(session_dir/"RESULT.json",result)
        return result
    finally:
        for child in children:
            if child.stdin and not child.stdin.closed:child.stdin.close()
        for child in children:
            try:child.wait(timeout=max(.1,min(5,deadline-time.monotonic())))
            except subprocess.TimeoutExpired:
                child.terminate()
                try:child.wait(timeout=2)
                except subprocess.TimeoutExpired:child.kill();child.wait()
        for stream in streams:stream.close()
        entry.update(saved_records=len(rows),worker_wall_s=time.monotonic()-started)
        atomic_json(root/"runtime.json",runtime)


def verify_preflight(root):
    root=Path(root);d,package,config,schedule,auth=checked_inputs(root)
    rows=d.validated_rows(root,schedule,config);start=auth["activation_saved_answers"]
    raw=(root/"responses.jsonl").read_bytes()
    if len(rows)!=start+4:raise ValueError("Exactly four new scheduled answers required for switch check")
    if hashlib.sha256(raw[:auth["activation_prefix_bytes"]]).hexdigest()!=auth["activation_prefix_sha256"]:
        raise ValueError("Previously saved main responses changed")
    runtime=read_json(root/"runtime.json")
    if any(s["pid"]==os.getpid() for s in runtime["sessions"]):raise ValueError("Fresh check process required")
    receipt={"passed":True,"code_sha256":file_digest(Path(__file__)),"saved_answers":len(rows),
        "prefix_bytes":len(raw),"prefix_sha256":hashlib.sha256(raw).hexdigest(),"check_pid":os.getpid(),
        "scope":"Four scheduled main answers; no extra scientific sampling. Order, parsing, feature and byte-preservation checks only."}
    atomic_json(root/"parallel_execution/preflight_memory_v2.json",receipt);return receipt


def run(root,first_four=False,session_s=3600):
    root=Path(root);d,package,config,schedule,auth=checked_inputs(root)
    if (root/"STOP_REQUESTED").exists():raise ValueError("Stop request present")
    rows=d.validated_rows(root,schedule,config,repair=True)
    through=auth["activation_saved_answers"]+4 if first_four else 3960
    if not first_four:
        receipt=read_json(root/"parallel_execution/preflight_memory_v2.json")
        raw=(root/"responses.jsonl").read_bytes()
        if (not receipt["passed"] or receipt["code_sha256"]!=file_digest(Path(__file__))
                or hashlib.sha256(raw[:receipt["prefix_bytes"]]).hexdigest()!=receipt["prefix_sha256"]):
            raise ValueError("Parallel preflight prefix changed")
    if len(rows)>=through:return {"saved_answers":len(rows),"new_published":0}
    if not 240<=session_s<=3600:raise ValueError("Bounded collection session required")
    session_dir=root/"parallel_execution/sessions"/uuid.uuid4().hex;session_dir.mkdir(parents=True)
    with d.collection_session(session_s,"main",LEDGER) as session:
        session.row.update(purpose="signed-parallel-main-v1: two label workers and serial features",
                           activity="main_collection_parallel_memory_v2",session_dir=str(session_dir.relative_to(root)))
        write_json(session.path,session.state)
        deadline=session.start+session.allowance-30;token=uuid.uuid4().hex
        env=dict(os.environ,FRAGILITY_PARALLEL_MAIN_TOKEN=token,HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",PYTHONDONTWRITEBYTECODE="1",PYTORCH_ENABLE_MPS_FALLBACK="0",PYTORCH_MPS_FAST_MATH="0")
        outcome=bounded_child([sys.executable,"-B",str(Path(__file__)),"coordinator","--root",str(root),
            "--through",str(through),"--deadline",str(deadline),"--token",token,"--session-dir",str(session_dir)],
            deadline=deadline,cwd=REPO,env=env)
        after=d.validated_rows(root,schedule,config)
        session.row.update(initial_records=len(rows),newly_published_answers=len(after)-len(rows),saved_answers=len(after))
    return {"saved_answers":len(after),"new_published":len(after)-len(rows),"worker":outcome,"budget":summary(LEDGER)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["run","check-preflight","coordinator","model-worker"])
    parser.add_argument("--root",type=Path,default=RUN);parser.add_argument("--first-four",action="store_true")
    parser.add_argument("--session-seconds",type=float,default=3600);parser.add_argument("--through",type=int)
    parser.add_argument("--deadline",type=float);parser.add_argument("--token");parser.add_argument("--session-dir",type=Path);parser.add_argument("--index",type=int)
    args=parser.parse_args()
    if args.action=="run":result=run(args.root,args.first_four,args.session_seconds)
    elif args.action=="check-preflight":result=verify_preflight(args.root)
    elif args.action=="coordinator":result=coordinator(args.root,args.through,args.deadline,args.token,args.session_dir)
    else:result=model_worker(args.root,args.session_dir,args.index,args.deadline,args.token)
    print(json.dumps(result,allow_nan=False),flush=True)
