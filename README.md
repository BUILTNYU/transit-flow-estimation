# transit-flow-estimation
This project contains two tools for transit flow estimation; one for schedule-based flow, one for static flow.
The orgnization and structure of these two tools are similar; they have two modes: assginent mode and estimation mode.

![Left: riders moving on a 5-stop, 3-route synthetic network, then estimated against true riders per vehicle. Right: the stop counts the tool sees, then estimated against true trips between stops](media/transit-flow-estimation-demo.gif)

*The schedule-based estimator on a synthetic network with 5 stops and 3 routes. It sees only the riders entering, exiting, and passing through each stop each minute. After 7 rounds, the average error is 1% for riders per vehicle, 5% for hourly trips between stops, and 21% for trips by 10-minute departure window. The counts are error-free and come from the same assignment model used in the estimation, and no vehicle is full in this example. Estimates were less stable in a test where vehicles filled up. The upper-level problem was solved with Clarabel instead of Gurobi.*

Welcome to point out the issues in these code. Welcome to use these code for research purpose, and please cite:

>Liu, Q., & Chow, J. Y. J. (2023). A congested schedule-based dynamic transit passenger flow estimator using stop count data. *Transportmetrica B: Transport Dynamics*, 11(1), 231-256. https://doi.org/10.1080/21680566.2022.2060370

Contributors:
Qi Liu, ql375@nyu.edu
Joseph Chow, joseph.chow@nyu.edu

## License

Released under the NYU Non-Commercial Research License. See [LICENSE.md](LICENSE.md). For commercial licensing, contact the NYU Office of Industrial Liaison.
