"""Bounded, isolated serial/two-process MPS comparison using completed training cases."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import plistlib
import re
import signal
import subprocess
import sys
import time

from prompt_fragility.io import file_digest, read_json, read_jsonl
from prompt_fragility.execution_v2.budget import BudgetSession, summary

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "runs/parallel_validation_2026-11-22"
LEDGER = REPO / "private_validation/study_budget_v2.json"


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2, allow_nan=False); stream.write("\n")
        stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)


def assignments(plan, phase):
    ids = [r["record_id"] for r in plan["records"]]
    groups = [ids] if phase.startswith("serial") else plan["parallel_assignments"]
    result = [list(reversed(group)) if phase.endswith("2") else list(group) for group in groups]
    if sorted(x for group in result for x in group) != sorted(ids):
        raise ValueError("Every fixed case must occur once per phase")
    return result


def resources():
    result = {}
    for name, command in (("power", ["pmset", "-g", "custom"]),
                          ("power_source", ["pmset", "-g", "batt"]),
                          ("thermal", ["pmset", "-g", "therm"]),
                          ("memory", ["memory_pressure", "-Q"]),
                          ("swap", ["sysctl", "vm.swapusage"])):
        output = subprocess.run(command, capture_output=True, text=True, timeout=10)
        result[name] = output.stdout + output.stderr
    match = re.search(r"free percentage:\s*(\d+)%", result["memory"])
    result["memory_free_percent"] = int(match.group(1)) if match else None
    data = plistlib.loads(subprocess.check_output(["ioreg", "-r", "-a", "-c", "IOAccelerator"], timeout=10))
    result["gpu"] = [item["PerformanceStatistics"] for item in data if "PerformanceStatistics" in item]
    return result


def worker(root, phase, index, deadline):
    root = Path(root); plan = read_json(root/"PLAN.json")
    active = [s for s in read_json(LEDGER)["sessions"] if s["status"] == "active"]
    if (len(active) != 1 or active[0]["pid"] != os.getppid()
            or not active[0]["purpose"].startswith("user-requested two-process MPS validation:")):
        raise ValueError("Budget-wrapped benchmark coordinator required before model loading")
    from prompt_fragility.execution_v2.backend import LabelOnlyBackend
    records = {r["record_id"]: r for r in plan["records"]}
    ids = assignments(plan, phase)[index]
    folder = root / phase; started = time.monotonic()
    engine = LabelOnlyBackend(plan["config"]); engine.deadline = deadline
    engine.warmup()
    reference = read_json(Path(plan["main_run"])/"reference_runtime.json")
    if engine.fingerprint != reference["backend_fingerprint"]:
        raise ValueError("Benchmark model fingerprint changed")
    atomic_json(folder/f"ready_{index}.json", {"pid": os.getpid(), "ready_monotonic": time.monotonic()})
    while not (folder/"START.json").exists():
        if time.monotonic() >= deadline: raise TimeoutError("Barrier deadline")
        time.sleep(.01)
    warm_start = time.monotonic(); rows = []
    for record_id in ids:
        if time.monotonic() + 10 >= deadline: raise TimeoutError("No time for next diagnostic answer")
        result = engine.infer(records[record_id], False)
        result.pop("features")
        result.update(record_id=record_id, phase=phase, worker=index, validation_only=True,
                      sample_seed=records[record_id]["sample_seed"])
        with (folder/f"responses_{index}.jsonl").open("a") as stream:
            stream.write(json.dumps(result, allow_nan=False)+"\n"); stream.flush(); os.fsync(stream.fileno())
        rows.append(result)
    finished = time.monotonic()
    atomic_json(folder/f"worker_{index}.json", {"records": len(rows), "warm_start_monotonic": warm_start,
        "finished_monotonic": finished, "loading_warmup_barrier_s": warm_start-started,
        "allocated_mps_bytes": engine.torch.mps.current_allocated_memory(),
        "driver_mps_bytes": engine.torch.mps.driver_allocated_memory()})


def stop_children(children):
    for child in children:
        if child.poll() is None:
            try: os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError: pass
    end = time.monotonic()+5
    for child in children:
        if child.poll() is None:
            try: child.wait(timeout=max(.01,end-time.monotonic()))
            except subprocess.TimeoutExpired:
                os.killpg(child.pid,signal.SIGKILL); child.wait()


def phase_run(root, phase, deadline):
    plan=read_json(root/"PLAN.json"); groups=assignments(plan,phase)
    folder=root/phase; folder.mkdir(exist_ok=False)
    started=time.monotonic(); before=resources(); children=[]; streams=[]
    if ("AC Power" not in before["power_source"]
            or not re.search(r"AC Power:[\s\S]*powermode\s+2\b", before["power"])):
        raise ValueError("Benchmark requires the same plugged-in High Power mode for every arm")
    env=dict(os.environ,HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",
             PYTHONDONTWRITEBYTECODE="1",PYTORCH_ENABLE_MPS_FALLBACK="0",PYTORCH_MPS_FAST_MATH="0")
    try:
        for index in range(len(groups)):
            stream=(folder/f"console_{index}.log").open("x");streams.append(stream)
            child=subprocess.Popen([sys.executable,"-B",str(Path(__file__)),"worker","--root",str(root),
                "--phase",phase,"--index",str(index),"--deadline",str(deadline)],cwd=REPO,env=env,
                stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            children.append(child)
        while not all((folder/f"ready_{i}.json").exists() for i in range(len(groups))):
            if time.monotonic() >= deadline:raise TimeoutError("Model preparation exceeded comparison allowance")
            if any(c.poll() is not None for c in children):raise RuntimeError("Benchmark worker failed before barrier")
            time.sleep(.05)
        released=time.monotonic();atomic_json(folder/"START.json",{"released_monotonic":released})
        while any(c.poll() is None for c in children):
            if time.monotonic() >= deadline:raise TimeoutError("Comparison allowance exhausted")
            if any(c.poll() not in (None,0) for c in children):raise RuntimeError("Benchmark worker failed")
            time.sleep(.05)
        if any(c.returncode for c in children):raise RuntimeError("Benchmark worker failed")
        end=time.monotonic()
        workers=[read_json(folder/f"worker_{i}.json") for i in range(len(groups))]
        rows=[r for i in range(len(groups)) for r in read_jsonl(folder/f"responses_{i}.jsonl")]
        if sorted(r["record_id"] for r in rows)!=sorted(x for group in groups for x in group):
            raise ValueError("Phase coverage mismatch")
        result={"phase":phase,"warm_wall_s":max(w["finished_monotonic"] for w in workers)-released,
            "end_to_end_wall_s":end-started,"rows":rows,"workers":workers,"resources_before":before,
            "resources_after":resources()}
        atomic_json(folder/"PHASE.json",result)
        print(json.dumps({"phase":phase,"answers":len(rows),"warm_wall_s":result["warm_wall_s"],
                          "end_to_end_wall_s":result["end_to_end_wall_s"]}),flush=True)
        return result
    finally:
        stop_children(children)
        for stream in streams:stream.close()


def summarize(plan, phases, historical):
    expected=set(plan["phase_order"])
    if set(phases)!=expected or len(phases)!=4:raise ValueError("All four fixed phases required")
    by_phase={name:{r["record_id"]:r for r in p["rows"]} for name,p in phases.items()}
    ids={r["record_id"] for r in plan["records"]}
    if any(set(rows)!=ids or len(phases[name]["rows"])!=4 for name,rows in by_phase.items()):
        raise ValueError("Each case must be present exactly once in each phase")
    keys=("response","generated_token_ids","truncated","output_tokens")
    same=lambda a,b:all(a[k]==b[k] for k in keys)
    exact={sid:all(same(by_phase["serial_1"][sid],rows[sid]) for rows in by_phase.values()) for sid in ids}
    old={sid:same(by_phase["serial_1"][sid],historical[sid]) for sid in ids}
    speedups={str(i):phases[f"serial_{i}"]["warm_wall_s"]/phases[f"parallel_{i}"]["warm_wall_s"] for i in (1,2)}
    overall=sum(phases[f"serial_{i}"]["warm_wall_s"] for i in (1,2))/sum(phases[f"parallel_{i}"]["warm_wall_s"] for i in (1,2))
    memory=[p["resources_after"]["memory_free_percent"] for p in phases.values()]
    eligible=all(exact.values()) and all(old.values()) and min(speedups.values())>=plan["minimum_speedup_each_round"]
    return {"diagnostic_answers":16,"same_exact_output_all_arms":all(exact.values()),
        "same_exact_output_as_preserved_main":all(old.values()),"exact_output_by_case":exact,
        "historical_match_by_case":old,"warm_speedup_each_round":speedups,"aggregate_warm_speedup":overall,
        "warm_time_reduction_fraction":1-1/overall,"memory_free_percent_after_phases":memory,
        "eligible_for_parallel_implementation_review":eligible,"parallel_main_authorized_by_result":False,
        "scope":"Small four-case label-only benchmark. It does not validate parallel feature extraction or authorize a new main collector. No hypothesis outcomes enter this decision."}


def run(root):
    root=Path(root);plan=read_json(root/"PLAN.json");main=Path(plan["main_run"])
    checks=read_json(root/"PROGRAM_CHECKS.json")
    if not checks["passed"] or checks["code_sha256"]!=file_digest(Path(__file__)):
        raise ValueError("Offline checks must match this benchmark implementation")
    status=summary(LEDGER)
    if status["active_reservations"] or not (main/"STOP_REQUESTED").exists():
        raise ValueError("Main collection must finish its bounded session before benchmarking")
    if status["remaining_to_hard_cap_s"]-18000<plan["max_wall_s"]:
        raise ValueError("Preserve the main analysis and stability reserve")
    if (root/"RESULTS.json").exists() or any((root/name).exists() for name in plan["phase_order"]):
        raise ValueError("Preserve existing benchmark phases; no automatic repeats")
    before={"responses":file_digest(main/"responses.jsonl"),"runtime":file_digest(main/"runtime.json")}
    historical={r["record_id"]:r for r in read_jsonl(main/"responses.jsonl")}
    atomic_json(root/"MAIN_BEFORE.json",before)
    with BudgetSession(LEDGER,"efficiency_validation",plan["max_wall_s"],"user-requested two-process MPS validation: 16 isolated diagnostic answers") as session:
        deadline=session.start+session.allowance-15;phases={}
        try:
            for phase in plan["phase_order"]:
                if time.monotonic()+120>=deadline:raise TimeoutError("Insufficient time for the next fixed phase")
                phases[phase]=phase_run(root,phase,deadline)
            result=summarize(plan,phases,historical)
            if before!={"responses":file_digest(main/"responses.jsonl"),"runtime":file_digest(main/"runtime.json")}:
                raise ValueError("Main data changed during isolated benchmark")
            result.update(main_data_unchanged=True,main_saved_answers=len(historical),
                phase_timings={name:{key:p[key] for key in ("warm_wall_s","end_to_end_wall_s")} for name,p in phases.items()},
                elapsed_s=time.monotonic()-session.start)
            atomic_json(root/"RESULTS.json",result);print(json.dumps(result,indent=2),flush=True)
        except BaseException as exc:
            atomic_json(root/"STOPPED.json",{"error":str(exc),"completed_phases":list(phases),"main_data_preserved":before["responses"]==file_digest(main/"responses.jsonl")})
            raise


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("action",choices=["run","worker"])
    parser.add_argument("--root",type=Path,default=ROOT);parser.add_argument("--phase");parser.add_argument("--index",type=int);parser.add_argument("--deadline",type=float)
    args=parser.parse_args()
    if args.action=="worker":worker(args.root,args.phase,args.index,args.deadline)
    else:run(args.root)
