import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from src.metrics import transformed_outcome

def test_class_transform_model():
    """
    Test the class-transformation model logic on a synthetic dataset.
    50,000 rows, treatment share 0.85, uplift 0.10 for x > 0 and 0 otherwise.
    Checks if predictions average 0.10 +/- 0.03 for x > 0 and 0.00 +/- 0.03 for x <= 0.
    """
    # Generate synthetic data
    rng = np.random.default_rng(42)
    n = 50000
    p_treatment = 0.85

    # feature x: half > 0, half <= 0
    x = rng.normal(0, 1, size=n)
    w = rng.binomial(1, p_treatment, size=n)

    # uplift is 0.10 for x > 0, 0 otherwise
    # let base conversion rate be 0.20
    base_rate = 0.20
    true_uplift = np.where(x > 0, 0.10, 0.0)

    p_y = base_rate + w * true_uplift
    y = rng.binomial(1, p_y)

    # The pipeline's target, with p the treatment share as in src/pipeline.py
    z_star = transformed_outcome(y, w, w.mean())

    # Fit regressor
    X = x.reshape(-1, 1)
    reg = HistGradientBoostingRegressor(random_state=42)
    reg.fit(X, z_star)

    # Predict
    preds = reg.predict(X)

    # Check predictions
    preds_pos = preds[x > 0]
    preds_neg = preds[x <= 0]

    mean_pos = preds_pos.mean()
    mean_neg = preds_neg.mean()

    # Expected: 0.10 +/- 0.03 for x > 0
    assert 0.07 <= mean_pos <= 0.13, f"Expected mean_pos ~ 0.10, got {mean_pos}"

    # Expected: 0.00 +/- 0.03 for x <= 0
    assert -0.03 <= mean_neg <= 0.03, f"Expected mean_neg ~ 0.00, got {mean_neg}"
