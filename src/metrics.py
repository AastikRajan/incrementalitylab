import numpy as np
import pandas as pd
from sklearn.metrics import auc

def transformed_outcome(y, w, p):
    # Z* = Y * (W - p) / (p * (1 - p)); E[Z*|X] is the uplift for any treatment share p
    return y * (w - p) / (p * (1 - p))

def qini_curve(y_true, w, y_pred):
    df = pd.DataFrame({'y': y_true, 'w': w, 'pred': y_pred})
    rng = np.random.default_rng(0)
    df['pred'] = df['pred'] + rng.uniform(0, 1e-9, size=len(df))
    df = df.sort_values('pred', ascending=False).reset_index(drop=True)

    df['y_t'] = df['y'] * df['w']
    df['y_c'] = df['y'] * (1 - df['w'])
    df['n_t'] = df['w']
    df['n_c'] = 1 - df['w']

    cum_y_t = df['y_t'].cumsum()
    cum_y_c = df['y_c'].cumsum()
    cum_n_t = df['n_t'].cumsum()
    cum_n_c = df['n_c'].cumsum()

    cum_n_c_safe = cum_n_c.replace(0, 1)
    qini = cum_y_t - cum_y_c * (cum_n_t / cum_n_c_safe)

    x = (np.arange(len(df)) + 1) / len(df)
    x = np.insert(x, 0, 0.0)
    qini = np.insert(qini.values, 0, 0.0)

    return x, qini

def qini_coeff(y_true, w, y_pred):
    x, qini = qini_curve(y_true, w, y_pred)
    model_area = auc(x, qini)
    random_area = qini[-1] / 2.0
    return model_area - random_area

def uplift_curve(y_true, w, y_pred):
    df = pd.DataFrame({'y': y_true, 'w': w, 'pred': y_pred})
    rng = np.random.default_rng(0)
    df['pred'] = df['pred'] + rng.uniform(0, 1e-9, size=len(df))
    df = df.sort_values('pred', ascending=False).reset_index(drop=True)

    df['y_t'] = df['y'] * df['w']
    df['y_c'] = df['y'] * (1 - df['w'])
    df['n_t'] = df['w']
    df['n_c'] = 1 - df['w']

    cum_y_t = df['y_t'].cumsum()
    cum_y_c = df['y_c'].cumsum()
    cum_n_t = df['n_t'].cumsum()
    cum_n_c = df['n_c'].cumsum()

    mean_t = cum_y_t / cum_n_t.replace(0, 1)
    mean_c = cum_y_c / cum_n_c.replace(0, 1)
    uplift = (mean_t - mean_c) * (cum_n_t + cum_n_c)

    x = (np.arange(len(df)) + 1) / len(df)
    x = np.insert(x, 0, 0.0)
    uplift = np.insert(uplift.values, 0, 0.0)

    return x, uplift

def perfect_uplift_curve(y_true, w):
    df = pd.DataFrame({'y': y_true, 'w': w})
    df['pred'] = df['y'] * df['w'] - df['y'] * (1 - df['w'])
    return uplift_curve(y_true, w, df['pred'].values)

def normalised_auuc(y_true, w, y_pred):
    x, u = uplift_curve(y_true, w, y_pred)
    x_perf, u_perf = perfect_uplift_curve(y_true, w)

    area_model = auc(x, u)
    area_perf = auc(x_perf, u_perf)
    area_rand = u[-1] / 2.0

    if (area_perf - area_rand) == 0:
        return 0.0

    return (area_model - area_rand) / (area_perf - area_rand)

def policy_lift_at_k(y_true, w, y_pred, k=0.3):
    df = pd.DataFrame({'y': y_true, 'w': w, 'pred': y_pred})
    rng = np.random.default_rng(0)
    df['pred'] = df['pred'] + rng.uniform(0, 1e-9, size=len(df))
    df = df.sort_values('pred', ascending=False).reset_index(drop=True)
    n_top = int(len(df) * k)
    if n_top == 0:
        return 0.0
    top = df.iloc[:n_top]

    mean_t = top[top['w'] == 1]['y'].mean()
    mean_c = top[top['w'] == 0]['y'].mean()

    if pd.isna(mean_t): mean_t = 0.0
    if pd.isna(mean_c): mean_c = 0.0

    return mean_t - mean_c

def bootstrap_metrics(y_true, w, y_pred, n_bootstraps=200, random_state=42):
    rng = np.random.RandomState(random_state)
    auucs = []
    qinis = []
    lifts_10 = []
    lifts_20 = []
    lifts_30 = []
    n = len(y_true)
    y_true_arr = np.array(y_true)
    w_arr = np.array(w)
    pred_arr = np.array(y_pred)

    for _ in range(n_bootstraps):
        idx = rng.randint(0, n, n)
        y_b = y_true_arr[idx]
        w_b = w_arr[idx]
        p_b = pred_arr[idx]

        auucs.append(normalised_auuc(y_b, w_b, p_b))
        qinis.append(qini_coeff(y_b, w_b, p_b))
        lifts_10.append(policy_lift_at_k(y_b, w_b, p_b, k=0.1))
        lifts_20.append(policy_lift_at_k(y_b, w_b, p_b, k=0.2))
        lifts_30.append(policy_lift_at_k(y_b, w_b, p_b, k=0.3))

    return {
        'auuc_mean': np.mean(auucs),
        'auuc_ci': (np.percentile(auucs, 2.5), np.percentile(auucs, 97.5)),
        'qini_mean': np.mean(qinis),
        'qini_ci': (np.percentile(qinis, 2.5), np.percentile(qinis, 97.5)),
        'lift_10_mean': np.mean(lifts_10),
        'lift_10_ci': (np.percentile(lifts_10, 2.5), np.percentile(lifts_10, 97.5)),
        'lift_20_mean': np.mean(lifts_20),
        'lift_20_ci': (np.percentile(lifts_20, 2.5), np.percentile(lifts_20, 97.5)),
        'lift_30_mean': np.mean(lifts_30),
        'lift_30_ci': (np.percentile(lifts_30, 2.5), np.percentile(lifts_30, 97.5)),
        # Per-resample values: the same seed and n give the same resamples for every policy, so two policies'
        # arrays can be differenced resample by resample (paired_diff_ci)
        'samples': {'auuc': np.array(auucs), 'lift_10': np.array(lifts_10),
                    'lift_20': np.array(lifts_20), 'lift_30': np.array(lifts_30)},
    }

def paired_diff_ci(a, b):
    """Mean and 95% percentile interval of a - b over paired bootstrap resamples."""
    d = np.asarray(a) - np.asarray(b)
    return d.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)

def decision_metrics(lift_policy, lift_random, budget_frac, population):
    targeted = int(population * budget_frac)
    inc_policy = int(round(lift_policy * targeted))
    inc_random = int(round(lift_random * targeted))
    ratio = round(inc_policy / inc_random, 2) if inc_random != 0 else float('inf')
    return inc_policy, inc_random, ratio
