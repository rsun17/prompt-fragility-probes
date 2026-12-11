"""Keep unused questions separate and prevent premature or incomplete panels."""
import importlib.util
from pathlib import Path

import pytest

spec=importlib.util.spec_from_file_location('confirmation_run',Path('scripts/run_confirmation_pilot.py'))
confirmation=importlib.util.module_from_spec(spec)
spec.loader.exec_module(confirmation)


def example_groups():
    return [{'source_id':f's{i}', 'structure_id':f'g{i}', 'family':'original' if j==0 else 'rewrite'}
            for i in range(100) for j in range(13)]


def test_unused_selection_uses_ids_and_preserves_order():
    rows=example_groups()
    development=[r for r in rows if r['family']=='original'][:20]
    selected=confirmation.select_unused(rows,list(reversed(development)))
    assert len(selected)==1040
    assert [r['source_id'] for r in selected if r['family']=='original']==[f's{i}' for i in range(20,100)]
    assert not {r['structure_id'] for r in selected}&{r['structure_id'] for r in development}
    rows[20*13]['structure_id']='g0'
    with pytest.raises(ValueError,match='unused structures'):
        confirmation.select_unused(rows,development)


def test_original_phase_stops_at_eighty_and_panel_phase_completes_partial_groups():
    assert confirmation.next_chunk('originals',0,0,0)==10
    assert confirmation.next_chunk('originals',77,0,60)==3
    assert confirmation.next_chunk('originals',80,0,60)==0
    assert confirmation.next_chunk('panels',80,0,60)==12
    assert confirmation.next_chunk('panels',80,5,60)==7
    assert confirmation.next_chunk('panels',80,719,60)==1
    assert confirmation.next_chunk('panels',80,720,60)==0
    assert confirmation.next_chunk('panels',80,0,0)==0
    with pytest.raises(ValueError,match='All eighty'):
        confirmation.next_chunk('panels',79,0,60)
    with pytest.raises(ValueError,match='Too many'):
        confirmation.next_chunk('panels',80,721,60)
    with pytest.raises(ValueError,match='after panels'):
        confirmation.next_chunk('originals',80,1,60)


def test_status_does_not_call_unfinished_groups_failure_free(tmp_path):
    from prompt_fragility.io import write_jsonl
    rows=[{'family':'original','source_id':'one','answer':'YES','correct':True,'truncated':False,'elapsed_s':1.}]
    rows += [{'family':'reorder','source_id':'one','answer':'YES','correct':True,'truncated':False,'elapsed_s':1.} for _ in range(11)]
    write_jsonl(tmp_path/'responses.jsonl',rows)
    result=confirmation.status(tmp_path)
    assert result['complete_rewrite_groups']==0 and result['groups_without_failure']==0
    rows.append({'family':'template','source_id':'one','answer':'NO','correct':False,'truncated':False,'elapsed_s':1.})
    write_jsonl(tmp_path/'responses.jsonl',rows)
    result=confirmation.status(tmp_path)
    assert result['complete_rewrite_groups']==1 and result['groups_with_failure']==1
    with (tmp_path/'responses.jsonl').open('ab') as stream:
        stream.write(b'{"partial')
    assert confirmation.status(tmp_path)==result
