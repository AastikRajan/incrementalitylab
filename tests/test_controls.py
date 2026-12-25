import numpy as np
import pandas as pd
from src.metrics import bootstrap_metrics, normalised_auuc, qini_coeff
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
import warnings
warnings.filterwarnings('ignore')

def test_positive_control():
    rng = np.random.RandomState(42)
    n = 10000
    X = rng.normal(size=(n, 5))
    T = rng.binomial(1, 0.5, size=n)

    baseline = X[:, 0] + X[:, 1]
    effect = np.where(X[:, 2] > 0, 5.0, 0.0) # True uplift is either 5 or 0
    true_uplift_continuous = effect

    # A T-learner on a continuous outcome must recover the planted effect
    reg_c = HistGradientBoostingRegressor(random_state=42)
    reg_c.fit(X[T == 0], baseline[T == 0] + rng.normal(size=np.sum(T == 0)))
    reg_t = HistGradientBoostingRegressor(random_state=42)
    reg_t.fit(X[T == 1], baseline[T == 1] + effect[T == 1] + rng.normal(size=np.sum(T == 1)))

    preds_uplift_reg = reg_t.predict(X) - reg_c.predict(X)

    correlation = np.corrcoef(preds_uplift_reg, true_uplift_continuous)[0, 1]

    assert correlation > 0.8, f"Correlation between predicted and true uplift is {correlation}, expected > 0.8"

def test_negative_control():
    rng = np.random.RandomState(42)
    n = 5000
    X = rng.normal(size=(n, 5))
    T = rng.binomial(1, 0.5, size=n)
    Y = X[:, 0] + rng.normal(size=n)
    Y = (Y > Y.mean()).astype(int)

    # Shuffle treatment
    T_shuffled = rng.permutation(T)

    X_train, X_test = X[:4000], X[4000:]
    Y_train, Y_test = Y[:4000], Y[4000:]
    T_train, T_test = T_shuffled[:4000], T_shuffled[4000:]

    clf_c = HistGradientBoostingClassifier(random_state=42)
    clf_c.fit(X_train[T_train == 0], Y_train[T_train == 0])

    clf_t = HistGradientBoostingClassifier(random_state=42)
    clf_t.fit(X_train[T_train == 1], Y_train[T_train == 1])

    preds = clf_t.predict_proba(X_test)[:, 1] - clf_c.predict_proba(X_test)[:, 1]

    res = bootstrap_metrics(Y_test, T_test, preds, n_bootstraps=50)

    assert res['auuc_ci'][0] <= 0 <= res['auuc_ci'][1], f"AUUC CI {res['auuc_ci']} does not include 0"
