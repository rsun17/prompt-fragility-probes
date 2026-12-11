from copy import deepcopy
import importlib.util
from pathlib import Path
from unittest.mock import patch
import pytest

SPEC=importlib.util.spec_from_file_location("parallel_validation",Path(__file__).with_name("parallel_validation.py"))
MODULE=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(MODULE)


def fixture():
    records=[{"record_id":str(i)} for i in range(4)]
    plan={"records":records,"parallel_assignments":[["0","3"],["1","2"]],
        "phase_order":["serial_1","parallel_1","parallel_2","serial_2"],"minimum_speedup_each_round":1.2}
    rows=[{**r,"response":"Answer: YES","generated_token_ids":[i,1],"truncated":False,"output_tokens":2} for i,r in enumerate(records)]
    phases={name:{"rows":deepcopy(rows),"warm_wall_s":20. if name.startswith("serial") else 10.,
                  "resources_after":{"memory_free_percent":50}} for name in plan["phase_order"]}
    return plan,phases,{r["record_id"]:r for r in rows}


def test_fixed_sixteen_answers_and_balanced_case_coverage():
    plan,_,_=fixture();before=deepcopy(plan)
    all_cases=[case for phase in plan["phase_order"] for group in MODULE.assignments(plan,phase) for case in group]
    assert len(all_cases)==16 and all(all_cases.count(str(i))==4 for i in range(4))
    assert MODULE.assignments(plan,"parallel_2")==[["3","0"],["2","1"]]
    assert plan==before


def test_parallel_wall_time_is_not_sum_of_worker_times():
    plan,phases,history=fixture();result=MODULE.summarize(plan,phases,history)
    assert result["aggregate_warm_speedup"]==2
    assert result["warm_time_reduction_fraction"]==.5
    assert result["eligible_for_parallel_implementation_review"]
    assert not result["parallel_main_authorized_by_result"]


def test_same_final_answer_does_not_hide_different_generated_tokens():
    plan,phases,history=fixture();phases["parallel_2"]["rows"][0]["generated_token_ids"]=[99,1]
    result=MODULE.summarize(plan,phases,history)
    assert not result["same_exact_output_all_arms"]
    assert not result["eligible_for_parallel_implementation_review"]


def test_each_round_must_support_speedup_and_old_answers_must_match():
    plan,phases,history=fixture();phases["parallel_2"]["warm_wall_s"]=19.
    assert not MODULE.summarize(plan,phases,history)["eligible_for_parallel_implementation_review"]
    history["0"]={**history["0"],"response":"Different response"}
    assert not MODULE.summarize(plan,phases,history)["same_exact_output_as_preserved_main"]


def test_incomplete_or_duplicate_phase_cases_are_rejected():
    plan,phases,history=fixture();phases["serial_2"]["rows"]=phases["serial_2"]["rows"][:-1]
    with pytest.raises(ValueError,match="exactly once"):MODULE.summarize(plan,phases,history)
    del phases["parallel_2"]
    with pytest.raises(ValueError,match="four"):MODULE.summarize(plan,phases,history)


def test_worker_cannot_load_a_model_without_live_coordinator_budget():
    plan,_,_=fixture()
    with patch.object(MODULE,"read_json",side_effect=[plan,{"sessions":[]}]), \
         pytest.raises(ValueError,match="Budget-wrapped"):
        MODULE.worker("unused","serial_1",0,1e12)
