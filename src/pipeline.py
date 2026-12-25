import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from scipy.stats import binomtest
import time
from metrics import bootstrap_metrics, qini_curve, transformed_outcome, decision_metrics, paired_diff_ci
import os

def main():
    start_time = time.time()
    df = pd.read_csv("data/sample.csv")
    download_size_mb = os.path.getsize("data/sample.csv") / (1024 * 1024)

    features = [f"f{i}" for i in range(12)]
    X = df[features]
    y = df['conversion']
    w = df['treatment']

    X_train, X_test, y_train, y_test, w_train, w_test = train_test_split(
        X, y, w, test_size=0.3, random_state=42
    )

    results = []
    plot_data = []

    # ATE on conversion with 95% bootstrap CI
    np.random.seed(42)
    def ate(y_t, y_c): return y_t.mean() - y_c.mean()
    y_t_all = y[w == 1].values
    y_c_all = y[w == 0].values
    ate_point = ate(y_t_all, y_c_all)

    ates = []
    for _ in range(200):
        t_samp = np.random.choice(y_t_all, size=len(y_t_all), replace=True)
        c_samp = np.random.choice(y_c_all, size=len(y_c_all), replace=True)
        ates.append(ate(t_samp, c_samp))
    ate_lower, ate_upper = np.percentile(ates, 2.5), np.percentile(ates, 97.5)
    print(f"ATE: {ate_point:.4f} 95% CI: [{ate_lower:.4f}, {ate_upper:.4f}]")

    # SRM Check
    treatment_count = w.sum()
    total_count = len(w)
    srm_pvalue = binomtest(treatment_count, total_count, p=0.85).pvalue
    treatment_share = treatment_count / total_count
    print(f"Treatment Share: {treatment_share:.4f}, SRM p-value vs 0.85: {srm_pvalue:.4e}")

    # Helper for adding policy to results
    def add_policy_results(name, y_true, w_true, preds):
        res = bootstrap_metrics(y_true, w_true, preds, n_bootstraps=200, random_state=42)
        results.append({
            'policy': name,
            'auuc_mean': res['auuc_mean'],
            'auuc_ci_lower': res['auuc_ci'][0],
            'auuc_ci_upper': res['auuc_ci'][1],
            'qini_mean': res['qini_mean'],
            'qini_ci_lower': res['qini_ci'][0],
            'qini_ci_upper': res['qini_ci'][1],
            'lift_10_mean': res['lift_10_mean'],
            'lift_10_ci_lower': res['lift_10_ci'][0],
            'lift_10_ci_upper': res['lift_10_ci'][1],
            'lift_20_mean': res['lift_20_mean'],
            'lift_20_ci_lower': res['lift_20_ci'][0],
            'lift_20_ci_upper': res['lift_20_ci'][1],
            'lift_30_mean': res['lift_30_mean'],
            'lift_30_ci_lower': res['lift_30_ci'][0],
            'lift_30_ci_upper': res['lift_30_ci'][1],
            'samples': res['samples'],
        })
        x_curve, q_curve = qini_curve(y_true, w_true, preds)
        plot_data.append((name, x_curve, q_curve))

    # Policy 1: Random
    print("Evaluating Random...")
    np.random.seed(42)
    pred_random = np.random.uniform(size=len(X_test))
    add_policy_results('Random', y_test.values, w_test.values, pred_random)

    # Policy 2: Response Model (predicts conversion ignoring treatment)
    print("Training Response Model...")
    clf_resp = HistGradientBoostingClassifier(random_state=42)
    clf_resp.fit(X_train, y_train)
    pred_resp = clf_resp.predict_proba(X_test)[:, 1]
    add_policy_results('Response Model', y_test.values, w_test.values, pred_resp)

    # Policy 3: T-learner
    print("Training T-learner...")
    X_train_c = X_train[w_train == 0]
    y_train_c = y_train[w_train == 0]
    X_train_t = X_train[w_train == 1]
    y_train_t = y_train[w_train == 1]

    clf_c = HistGradientBoostingClassifier(random_state=42)
    clf_c.fit(X_train_c, y_train_c)

    clf_t = HistGradientBoostingClassifier(random_state=42)
    clf_t.fit(X_train_t, y_train_t)

    pred_t_learner = clf_t.predict_proba(X_test)[:, 1] - clf_c.predict_proba(X_test)[:, 1]
    add_policy_results('T-learner', y_test.values, w_test.values, pred_t_learner)

    # Policy 4: X-learner
    print("Training X-learner...")
    d_train_c = clf_t.predict_proba(X_train_c)[:, 1] - y_train_c
    d_train_t = y_train_t - clf_c.predict_proba(X_train_t)[:, 1]

    reg_c = HistGradientBoostingRegressor(random_state=42)
    reg_c.fit(X_train_c, d_train_c)
    reg_t = HistGradientBoostingRegressor(random_state=42)
    reg_t.fit(X_train_t, d_train_t)

    p = w_train.mean()
    pred_x_learner = p * reg_c.predict(X_test) + (1 - p) * reg_t.predict(X_test)
    add_policy_results('X-learner', y_test.values, w_test.values, pred_x_learner)

    # Policy 5: Class-Transformation Model
    print("Training Class-Transformation Model...")
    z_star_train = transformed_outcome(y_train, w_train, w_train.mean())
    reg_z = HistGradientBoostingRegressor(random_state=42)
    reg_z.fit(X_train, z_star_train)

    # The predictions are equal to the expected uplift E[Z*|X]
    pred_class_transform = reg_z.predict(X_test)
    add_policy_results('Class-Transformation', y_test.values, w_test.values, pred_class_transform)

    runtime_seconds = time.time() - start_time

    # Save results to markdown
    with open("reports/results.md", "w") as f:
        f.write("# Model Evaluation Results\n\n")

        f.write("## Overall Statistics\n")
        f.write(f"- **ATE on Conversion**: {ate_point:.4f} (95% CI: [{ate_lower:.4f}, {ate_upper:.4f}])\n")
        f.write(f"- **Treatment Share**: {treatment_share:.4f}\n")
        f.write(f"- **SRM p-value (vs 0.85)**: {srm_pvalue:.4e}\n")
        # What random targeting yields on the evaluation set, in expectation: its average effect
        ate_test = y_test[w_test == 1].mean() - y_test[w_test == 0].mean()
        f.write(f"- **ATE on Conversion, test set (30%)**: {ate_test:.4f}\n\n")

        f.write("## Model Performance\n")
        f.write(f"| Policy | Normalised AUUC | AUUC 95% CI | Qini Coefficient | Qini 95% CI | Lift @10% | Lift @10% 95% CI | Lift @20% | Lift @20% 95% CI | Lift @30% | Lift @30% 95% CI |\n")
        f.write("|---|---|---|---|---|---|---|---|---|---|---|\n")
        for r in results:
            auuc = f"{r['auuc_mean']:.4f}"
            auuc_ci = f"[{r['auuc_ci_lower']:.4f}, {r['auuc_ci_upper']:.4f}]"
            qini = f"{r['qini_mean']:.4f}"
            qini_ci = f"[{r['qini_ci_lower']:.4f}, {r['qini_ci_upper']:.4f}]"
            lift10 = f"{r['lift_10_mean']:.4f}"
            lift10_ci = f"[{r['lift_10_ci_lower']:.4f}, {r['lift_10_ci_upper']:.4f}]"
            lift20 = f"{r['lift_20_mean']:.4f}"
            lift20_ci = f"[{r['lift_20_ci_lower']:.4f}, {r['lift_20_ci_upper']:.4f}]"
            lift30 = f"{r['lift_30_mean']:.4f}"
            lift30_ci = f"[{r['lift_30_ci_lower']:.4f}, {r['lift_30_ci_upper']:.4f}]"

            f.write(f"| {r['policy']} | {auuc} | {auuc_ci} | {qini} | {qini_ci} | {lift10} | {lift10_ci} | {lift20} | {lift20_ci} | {lift30} | {lift30_ci} |\n")

        resp = next(r for r in results if r['policy'] == 'Response Model')
        best = max((r for r in results if r['policy'] not in ('Random', 'Response Model')), key=lambda r: r['auuc_mean'])
        f.write("\n## Response model vs uplift models\n")
        f.write("A response model ranks people likely to convert anyway; an uplift model ranks people the treatment "
                "changes. These are different targets, and they only agree when likely converters are also the most "
                f"persuadable. Here the response model scores normalised AUUC {resp['auuc_mean']:.3f} "
                f"[{resp['auuc_ci_lower']:.3f}, {resp['auuc_ci_upper']:.3f}] and the best uplift model ({best['policy']}) "
                f"{best['auuc_mean']:.3f} [{best['auuc_ci_lower']:.3f}, {best['auuc_ci_upper']:.3f}]. ")
        # Overlapping intervals are not a test: compare the two on the same resamples
        d, d_lo, d_hi = paired_diff_ci(best['samples']['auuc'], resp['samples']['auuc'])
        f.write(f"On the same 200 resamples, {best['policy']} minus the response model is {d:+.3f} [{d_lo:+.3f}, {d_hi:+.3f}]. ")
        if d_lo <= 0 <= d_hi:
            f.write("That interval includes 0: this data detects no difference between the response model and the best "
                    "uplift model (a finding about this dataset, not a general rule).\n")
        elif d > 0:
            f.write("That interval excludes 0: the uplift model ranks the persuadable better than the response model.\n")
        else:
            f.write("That interval excludes 0: the response model ranks better than the best uplift model on this data.\n")

        f.write("\n## Decision at a fixed budget\n")
        f.write("Extra conversions caused by the ad when each policy's top 10%, 20% or 30% of 100,000 users are targeted "
                "(95% bootstrap interval), and the ratio to targeting the same number of users at random, which in "
                "expectation yields the test-set average effect per user:\n\n")
        f.write("| Policy | Budget 10% | Budget 20% | Budget 30% |\n")
        f.write("|---|---|---|---|\n")

        pop = 100000
        budgets = [0.1, 0.2, 0.3]
        f.write("| Random (average effect) | " + " | ".join(str(decision_metrics(ate_test, ate_test, b, pop)[1]) for b in budgets) + " |\n")

        for r in results:
            if r['policy'] == 'Random': continue
            row_cols = []
            for b in budgets:
                k_str = str(int(b*100))
                lift_mean = r[f'lift_{k_str}_mean']
                lift_lower = r[f'lift_{k_str}_ci_lower']
                lift_upper = r[f'lift_{k_str}_ci_upper']
                inc_pol, inc_rand, ratio = decision_metrics(lift_mean, ate_test, b, pop)
                inc_lower = int(round(lift_lower * b * pop))
                inc_upper = int(round(lift_upper * b * pop))
                row_cols.append(f"{inc_pol} [{inc_lower}, {inc_upper}] ({ratio:.2f}x random)")
            f.write(f"| {r['policy']} | {' | '.join(row_cols)} |\n")

        best_20 = max((r for r in results if r['policy'] != 'Random'), key=lambda r: r['lift_20_mean'])
        best_20_name = best_20['policy']
        resp_res = next(r for r in results if r['policy'] == 'Response Model')

        b_inc = decision_metrics(best_20['lift_20_mean'], ate_test, 0.2, pop)[0]
        if best_20_name == 'Response Model':
            sentence = f"At a 20% budget the response model gives the most incremental conversions ({b_inc})."
        else:
            r_inc = decision_metrics(resp_res['lift_20_mean'], ate_test, 0.2, pop)[0]
            n20 = int(0.2 * pop)
            d, d_lo, d_hi = paired_diff_ci(best_20['samples']['lift_20'], resp_res['samples']['lift_20'])
            sentence = (f"At a 20% budget {best_20_name} gives the most incremental conversions, {b_inc}, against the "
                        f"response model's {r_inc}; on the same resamples the difference is {d * n20:+.0f} "
                        f"[{d_lo * n20:+.0f}, {d_hi * n20:+.0f}], ")
            if d_lo <= 0 <= d_hi:
                sentence += "an interval that includes 0, so this data cannot tell the two apart."
            else:
                sentence += "an interval that excludes 0."

        f.write(f"\n{sentence}\n")
        f.write("\n## Run Information\n")
        f.write(f"Pipeline executed in {runtime_seconds:.1f} seconds processing a {download_size_mb:.1f} MB dataset.\n")

    # Plot Qini curves
    plt.figure(figsize=(10, 6))
    for name, x, q in plot_data:
        plt.plot(x, q, label=name)
    plt.xlabel("Fraction of population targeted")
    plt.ylabel("Cumulative incremental conversions")
    plt.title("Qini Curves")
    plt.legend()
    plt.grid(True)
    plt.savefig("reports/qini.png")

if __name__ == "__main__":
    main()
