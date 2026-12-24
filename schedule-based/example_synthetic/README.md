# Synthetic example (open-source solver)

A small test case for the schedule-based tool: 5 stops, 3 one-way routes, 40-rider vehicles, and 390 trips departing over one hour. This is the example animated in the main README. It uses Clarabel, so no Gurobi license is needed.

## How to run

From the `schedule-based` folder:

```
pip install numpy scipy clarabel
cp -r transit_flow_estimation run_synthetic
cp example_synthetic/config/* run_synthetic/config/
cp example_synthetic/data/* run_synthetic/data/
cd run_synthetic
python3 transit_flow_estimation.py
```

Enter `2` for estimation. Expect 9 rounds of roughly 4 to 5 minutes each. Nearly all of that time is the rider assignment step, not the solver.

Then compare the estimate with the true flows:

```
python3 ../example_synthetic/compare_with_truth.py
```

## Expected result

| Round | Riders per vehicle | Trips, full hour | Trips, by 10-minute departure window |
|---|---|---|---|
| 1 | 17.1% | 33.8% | 41.3% |
| 3 | 7.8% | 18.4% | 24.2% |
| 5 | 1.6% | 6.4% | 15.4% |
| 9 | 0.7% | 4.0% | 9.5% |

Each figure is the sum of absolute errors divided by the true total.

## Contents

- `config`, `data`: inputs for the tool. The counts are every minute at every stop.
- `truth`: the OD flows and link flows used to generate the counts. The estimator does not read these.
- `compare_with_truth.py`: prints the table above.

The counts are error-free and were generated with the tool's own assignment model, so this example checks that the method works as intended. It does not show how accurate the tool would be with real counts.
