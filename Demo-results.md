# OCPP TruthCheck AI  /  Demo results

At minute five, we use the messages received so far to predict an unexpected stop. The public logs contain no confirmed fault stops. We simulated failures and recoveries to test the pipeline. These results apply to this exercise only.

## Three examples to present

### 1. charger6 / P043  /  Likely success

Failure score **0.065**. Observed meter gain **5.834 kWh**. All five readings arrived and the meter advanced while charging.

Continue monitoring. Confirm energy delivered and the stop reason at the end.

Public log. The session delivered 150.39 kWh over 113.0 minutes. Stop reason: Local. Positive energy is our success proxy. The driver's target is unknown.

### 2. charger6 / P043-S  /  Likely failure

Failure score **0.752**. Observed meter gain **1.970 kWh**. The meter gained less than 1 Wh during 2 charging intervals.

Compare the meter and power logs. Check for a scheduled pause before reporting a fault.

Simulation. Scenario: freeze. Simulated unexpected stop at minute 6.

### 3. charger8 / P001-S  /  Likely success

Failure score **0.295**. Observed meter gain **6.177 kWh**. A recorded pause is excluded from low-power and flat-meter checks.

Continue monitoring. Confirm energy delivered and the stop reason at the end.

Simulation. Scenario: pause. Simulated normal finish.

## Results on chargers 6, 7 and 8

We used 100 training examples, 26 validation examples and 38 test examples. The test set contains 19 public examples and 19 simulated variations, including 13 simulated failures. Each public example and its variation stayed in the same split.

| Method | Precision | Recall | F1 | PR-AUC | False alarms | Alerts in error per charger-day |
|---|---:|---:|---:|---:|---:|---:|
| Basic rules | 1.000 | 0.231 | 0.375 | 0.494 | 0.000 | 0.000 |
| Enhanced rules | 0.900 | 0.692 | 0.783 | 0.728 | 1.000 | 0.333 |
| MLP seed 1 | 0.833 | 0.769 | 0.800 | 0.905 | 2.000 | 0.667 |
| MLP seed 2 | 0.923 | 0.923 | 0.923 | 0.954 | 1.000 | 0.333 |
| MLP seed 3 | 0.923 | 0.923 | 0.923 | 0.944 | 1.000 | 0.333 |
| MLP mean | 0.893 | 0.872 | 0.882 | 0.934 | 1.333 | 0.444 |

The mean F1 difference from the basic rules is **+0.507**. The course target was +0.100. The difference from the enhanced rules is **+0.099**. The app uses seed 2, selected by validation F1 and then validation loss.

PR-AUC uses stepwise average precision with tied scores grouped. A charger-day is one charger on one observed UTC date. The simulated variations reuse the date of their public source, so these are classroom counts rather than an estimate of service volume.

## False alarms by charger and day

| Charger / day | Basic | Enhanced | Seed 1 | Seed 2 | Seed 3 |
|---|---:|---:|---:|---:|---:|
| charger6 / 2025-08-27 | 0 | 0 | 0 | 0 | 0 |
| charger7 / 2025-08-27 | 0 | 1 | 2 | 1 | 1 |
| charger8 / 2025-08-27 | 0 | 0 | 0 | 0 | 0 |

## Where predictions can go wrong

For P021 and P021-S the first five minutes are identical. Only the second example has an assigned late failure. Both must receive the same score. A correct warning is therefore impossible for one of these two examples at this cutoff. Inspect the complete session before concluding that the hardware failed.

The model score is uncalibrated. A high score is a reason to inspect the logs. A low score does not guarantee completion. Real evaluation requires approved MEDCO logs with reliable stop labels and time of receipt.

Public sample source: [Hivemind Technologies, Data Engineering Challenge](https://github.com/HivemindTechnologies/data-engineering-challenge).
