# Incrementality Lab

Uplift modelling on a reproducible 1,000,000-row random sample of the public Criteo uplift dataset.

**Finding.** On this randomised ad experiment, a plain response model ("who will convert") ranks users as well as
the best uplift model ("who will convert because of the ad"): normalised AUUC 0.216 against 0.209 for the X-learner,
and their paired bootstrap difference, -0.007 [-0.109, +0.108], includes 0. Targeting the top 20% of 100,000 users
by either one gives an estimated 121 or 122 extra conversions (difference +1 [-22, +30]), 3.90x and 3.94x what targeting the
same number at random gives.

## Problem
An ad budget should go to the users the ad persuades, not to users who would convert anyway. A response model ranks
users by how likely they are to convert; an uplift model ranks them by how much the ad raises that chance. The two
agree only when the likeliest converters are also the most persuadable. This repo measures which ranking finds more
ad-caused conversions in a real randomised experiment, with intervals on every number.

## Data
Criteo's uplift dataset (Hugging Face `criteo/criteo-uplift`, licence CC BY-NC-SA 4.0: non-commercial use only):
users of randomised ad campaigns in which a random part of users was held out from the ads. Each row has 12
anonymised features (f0-f11), the treatment flag and two outcomes (visit, conversion). Paper: Diemert, Betlei, Renaudin and
Amini, "A Large Scale Benchmark for Uplift Modeling", AdKDD 2018. `src/download.py` draws a
1,000,000-row random sample (seed 42); the data is downloaded when the pipeline runs and is never committed.

## Method
Compare five targeting policies: random, response model, two-model (T-learner), X-learner, and a class-transformation uplift model. Evaluation metrics include Normalised AUUC, Qini Coefficient, and Policy Lift at top 10%, 20%, and 30% targeted. Every metric has a 95% bootstrap interval from 200 resamples.

## Results
### Overall Statistics
- **ATE on Conversion**: 0.0012 (95% CI: [0.0010, 0.0015])
- **Treatment Share**: 0.8497
- **SRM p-value (vs 0.85)**: 4.0712e-01
- **ATE on Conversion, test set (30%)**: 0.0016

### Model Performance
| Policy | Normalised AUUC | AUUC 95% CI | Qini Coefficient | Qini 95% CI | Lift @10% | Lift @10% 95% CI | Lift @20% | Lift @20% 95% CI | Lift @30% | Lift @30% 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|
| Random | 0.0034 | [-0.0409, 0.0569] | 2.2530 | [-25.6116, 34.6323] | 0.0020 | [0.0009, 0.0030] | 0.0018 | [0.0009, 0.0028] | 0.0019 | [0.0012, 0.0026] |
| Response Model | 0.2164 | [0.1198, 0.3170] | 132.0603 | [78.6913, 185.7146] | 0.0102 | [0.0056, 0.0144] | 0.0061 | [0.0039, 0.0080] | 0.0044 | [0.0030, 0.0058] |
| T-learner | 0.0833 | [0.0049, 0.1691] | 51.0973 | [3.6642, 100.6594] | 0.0078 | [0.0040, 0.0112] | 0.0047 | [0.0030, 0.0064] | 0.0033 | [0.0022, 0.0044] |
| X-learner | 0.2091 | [0.1313, 0.2942] | 128.6211 | [82.2330, 185.1606] | 0.0109 | [0.0077, 0.0144] | 0.0061 | [0.0045, 0.0078] | 0.0042 | [0.0031, 0.0053] |
| Class-Transformation | 0.2029 | [0.1134, 0.2904] | 124.2823 | [72.7993, 175.1163] | 0.0104 | [0.0068, 0.0137] | 0.0059 | [0.0042, 0.0078] | 0.0041 | [0.0030, 0.0053] |

### Response model vs uplift models
A response model ranks people likely to convert anyway; an uplift model ranks people the treatment changes. These are different targets, and they only agree when likely converters are also the most persuadable. Here the response model scores normalised AUUC 0.216 [0.120, 0.317] and the best uplift model (X-learner) 0.209 [0.131, 0.294]. On the same 200 resamples, X-learner minus the response model is -0.007 [-0.109, +0.108]. That interval includes 0: this data detects no difference between the response model and the best uplift model (a finding about this dataset, not a general rule).

### Decision at a fixed budget
Extra conversions caused by the ad when each policy's top 10%, 20% or 30% of 100,000 users are targeted (95% bootstrap interval), and the ratio to targeting the same number of users at random, which in expectation yields the test-set average effect per user:

| Policy | Budget 10% | Budget 20% | Budget 30% |
|---|---|---|---|
| Random (average effect) | 16 | 31 | 47 |
| Response Model | 102 [56, 144] (6.38x random) | 121 [78, 160] (3.90x random) | 132 [90, 173] (2.81x random) |
| T-learner | 78 [40, 112] (4.88x random) | 95 [60, 127] (3.06x random) | 99 [66, 131] (2.11x random) |
| X-learner | 109 [77, 144] (6.81x random) | 122 [90, 156] (3.94x random) | 127 [94, 159] (2.70x random) |
| Class-Transformation | 104 [68, 137] (6.50x random) | 118 [85, 155] (3.81x random) | 123 [91, 159] (2.62x random) |

At a 20% budget X-learner gives the most incremental conversions, 122, against the response model's 121; on the same resamples the difference is +1 [-22, +30], an interval that includes 0, so this data cannot tell the two apart.

### Run Information
Pipeline executed in 166.3 seconds processing a 220.6 MB dataset.


## Limits
- The results above reproduce exactly with the versions pinned in `requirements.txt`. With older libraries the same pipeline gave similar normalised AUUC. What holds in both runs is that every model beats random targeting and none clearly beats the response model.
- The average effect is tiny, so 1,000,000 rows still give wide intervals.
- Criteo published the data after a non-uniform subsampling, so the conversion counts compare the policies with each other; they are not what a real campaign would earn.
- All targeting numbers are estimates on held-out rows (30% of the sample). No policy was run live.

## Run
1. Set up the environment and install dependencies:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```
2. Run the pipeline:
   ```bash
   make all
   ```
3. Results are saved in `reports/results.md` and `reports/qini.png`.

## Licence
The code is under the MIT licence. The Criteo data keep their own licence (CC BY-NC-SA, non-commercial).

Built with AI coding agents (Jules, Claude Code) under my direction.
