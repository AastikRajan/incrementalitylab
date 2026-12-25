import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
import os

import pytest

def test_no_leakage():
    if not os.path.exists("data/sample.csv"):
        pytest.skip("data/sample.csv is missing")
    df = pd.read_csv("data/sample.csv")
    features = [f"f{i}" for i in range(12)]

    X = df[features]
    y = df['treatment']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    clf = LGBMClassifier(random_state=42)
    clf.fit(X_train, y_train)
    preds = clf.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(y_test, preds)
    assert auc < 0.55, f"Leakage detected! AUC: {auc}"

def test_mutation_check():
    if not os.path.exists("data/sample.csv"):
        pytest.skip("data/sample.csv is missing")
    df = pd.read_csv("data/sample.csv")

    X_clean = df[[f"f{i}" for i in range(12)]]
    y = df['treatment']
    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_clean, y, test_size=0.2, random_state=42)
    clf_c = LGBMClassifier(random_state=42)
    clf_c.fit(X_train_c, y_train_c)
    auc_clean = roc_auc_score(y_test_c, clf_c.predict_proba(X_test_c)[:, 1])

    X_mut = df[[f"f{i}" for i in range(12)] + ["exposure"]]
    X_train_m, X_test_m, y_train_m, y_test_m = train_test_split(X_mut, y, test_size=0.2, random_state=42)
    clf_m = LGBMClassifier(random_state=42)
    clf_m.fit(X_train_m, y_train_m)
    auc_mut = roc_auc_score(y_test_m, clf_m.predict_proba(X_test_m)[:, 1])

    assert auc_mut > auc_clean + 0.01, f"Mutation failed to detect leak: clean={auc_clean}, mut={auc_mut}"
