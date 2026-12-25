import pytest
from src.metrics import decision_metrics

def test_decision_table_function():
    inc_policy, inc_random, ratio = decision_metrics(0.0061, 0.0018, 0.2, 100000)
    assert inc_policy == 122
    assert inc_random == 36
    assert ratio == 3.39
