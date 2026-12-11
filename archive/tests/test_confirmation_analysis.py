"""Planning calculations must not turn unreadable responses into reasoning errors."""
import importlib.util
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path('scripts').resolve()))
spec=importlib.util.spec_from_file_location('confirmation_analysis',Path('scripts/analyze_confirmation_pilot.py'))
analysis=importlib.util.module_from_spec(spec);spec.loader.exec_module(analysis)


def test_wilson_limits_and_conservative_source_supply():
    assert analysis.wilson(0,80,1.96)[0]==0.
    assert analysis.wilson(80,80,1.96)[1]==pytest.approx(1.)
    high=analysis.supply(72); low=analysis.supply(40)
    assert high['one_sided_90pct_lower_rate']<high['observed_pass_rate']
    assert all(c['supply_pass'] for c in high['candidates'])
    assert not any(c['supply_pass'] for c in low['candidates'])
    assert all(sum(c['quotas'])==c['N'] and c['maximum_original_calls']==2*c['N'] for c in high['candidates'])


def test_readable_wrong_is_distinct_from_cutoff_and_bad_format():
    values=[('YES',True,None),('NO',False,'semantic'),(None,False,'truncated'),(None,False,'missing')]
    rows=[{'gold':'YES','readouts':{'normalized_answer_v1':{'answer':a,'correct':c,'error_type':e}}} for a,c,e in values]
    result=analysis.readings(rows,'normalized_answer_v1')
    assert result['total']==4 and result['correct']==1 and result['readable']==2
    assert result['wrong']==1 and result['cut_off']==1 and result['other_unreadable']==1
