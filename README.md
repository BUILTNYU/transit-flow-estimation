# SCOUT: Stop COUnts to Transit flows

*Formerly Transit Flow Estimation.*

This project contains two tools for transit flow estimation; one for schedule-based flow, one for static flow.
The orgnization and structure of these two tools are similar; they have two modes: assginent mode and estimation mode.

![Left: riders moving on a 5-stop, 3-route synthetic network, then estimated against true riders per vehicle. Right: the stop counts the tool sees, then estimated against true trips between stops](media/transit-flow-estimation-demo.gif)

*The schedule-based estimator on a synthetic network with 5 stops and 3 routes. It sees only the riders entering, exiting, and passing through each stop each minute. After 9 rounds, the average error is about 1% for riders per vehicle, 4% for hourly trips between stops, and 9% for trips by 10-minute departure window. The counts are error-free and come from the same assignment model used in the estimation, and no vehicle is full in this example. With vehicles half the size, some filled up and the estimate had not settled after 9 rounds; trips by departure window were still about 40% off.*

Welcome to point out the issues in these code. Welcome to use these code for research purpose, and please cite:

>Liu, Q., & Chow, J. Y. J. (2023). A congested schedule-based dynamic transit passenger flow estimator using stop count data. *Transportmetrica B: Transport Dynamics*, 11(1), 231-256. https://doi.org/10.1080/21680566.2022.2060370

## Run it without a Gurobi license

**Update: December 24, 2026.** The schedule-based tool can now use [Clarabel](https://clarabel.org), a free open-source solver, in place of Gurobi. Install it with `pip install clarabel scipy`, then set this in `config/config.json`:

```
"QUADRATIC_PROG_SOLVING_PKG": "clarabel"
```

It solves the same least-squares problem as the Gurobi option. On small test problems, the two reached the same objective value. Several sets of trips can fit the counts equally well, so the individual flows they return can differ. Gurobi remains the default setting.

To try it, see the [synthetic example](schedule-based/example_synthetic), which reproduces the animation above.

Contributors:
Qi Liu, ql375@nyu.edu
Joseph Chow, joseph.chow@nyu.edu

## License

Released under the NYU Non-Commercial Research License. See [LICENSE.md](LICENSE.md). For commercial licensing, contact the NYU Office of Industrial Liaison.
