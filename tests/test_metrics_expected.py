import numpy as np
import pandas as pd
from src.metrics import normalised_auuc

def test_metrics_expected_values():
    # Synthetic dataset where uplift = 0.1 for feature x > 0 and 0 otherwise
    # Treatment randomised 50/50, 20,000 rows, seeded
    np.random.seed(42)
    n = 20000
    x = np.random.normal(0, 1, n)
    w = np.random.binomial(1, 0.5, n)

    true_uplift = np.where(x > 0, 0.1, 0.0)

    # baseline conversion = 0.1
    p_y = np.clip(0.1 + w * true_uplift, 0, 1)
    y = np.random.binomial(1, p_y)

    # Sanity check of the normalisation: the observed-outcome ordering (treated converters first,
    # control converters last) is the ordering the denominator uses, so it must score 1
    perf_pred = y * w - y * (1 - w)
    auuc_perf = normalised_auuc(y, w, perf_pred)
    assert auuc_perf > 0.9, f"Expected perfect normalized AUUC > 0.9, got {auuc_perf}"

    # a random ranking near 0 (|x| < 0.1)
    pred_random = np.random.uniform(0, 1, n)
    auuc_rand = normalised_auuc(y, w, pred_random)
    assert abs(auuc_rand) < 0.1, f"Expected random normalized AUUC < 0.1, got {auuc_rand}"

    # a response model on a dataset where baseline conversion depends on x but uplift does not
    # scores normalised AUUC near 0 (|x| < 0.1) (negative control).
    base_conv2 = np.clip(0.1 + 0.2 * (x > 0), 0, 1)
    true_uplift2 = 0.05
    p_y2 = np.clip(base_conv2 + w * true_uplift2, 0, 1)
    y2 = np.random.binomial(1, p_y2)

    # the response model predicts the base conversion well
    pred_resp = base_conv2
    auuc_resp = normalised_auuc(y2, w, pred_resp)
    assert abs(auuc_resp) < 0.1, f"Expected response model normalized AUUC < 0.1, got {auuc_resp}"
