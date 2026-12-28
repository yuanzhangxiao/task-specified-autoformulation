# From selected times to a physical hypothesis

28 December 2026 · [Main protocol](PHASE_C_PHYSICAL_EVIDENCE_PLAN.md) · Follow-up questions, outside the primary comparison

A first assessment of the registered panels found five clean matches at the selected times but only four over the dense time grids. The F6P coordinate moved from error 0.054 to 0.103 in pilot SDs at a tolerance of 0.10. This motivates a general coverage check. The primary comparisons and all forecast records stay fixed.

* Split each assessment trajectory into equal-duration tenths. Show the distribution of residuals under the original pilot calibration and the best common calibration on the complete grid. Report the fraction of squared error and the largest discrepancy in each bin. Do not select a time or new calibration to change a primary verdict.
* Ask what a sparse design can certify about the **whole grid**. Derive an impossibility bound without assumptions on the omitted values. Under a stated curvature bound on residuals relative to a fixed prediction, give a sufficient rule by interpolating the residuals. Use a grid with endpoints and 1, 2, 4, 8, 16, 32, 64, 128 and 256 equal intervals per event, rounded to the nearest available time. Audit the rule against the actually available complete grid afterward. No audited curvature is a prospectively supplied assumption. No extension of the registered posterior to unmeasured positions is implied.
* Independently check Orion's three-world physical example with a finite, costed menu of Gaussian observations. Give bounds for arbitrary finite menus and check the minimum for two competing explanations by direct integration. Report a counterexample with a shared response to an imperfect intervention. Do not equate relative model preference with absolute adequacy.
* Check posterior coverage on synthetic observations generated under the working prior. Include a near-margin case, boundary nulls on each side, a miss by all models and correlated or biased observations. Treat these as numerical checks of the calculations and their assumptions. They cannot validate a real instrument model.
* Quantify the gap between the sufficient and necessary repeat counts when the registered brackets are wide. Additional trial budgets are exploratory. Use fresh random draws or analytic probability bounds for them. Do not stop an actual experiment when a preselected fixed-budget analysis first looks favorable.

These are secondary studies. None may choose a new forecast, change the registered measurement locations or retune an acceptance threshold.

### Integer budget check

The powers of two in the first table are a measurement grid. Conditional on the clean assessment mean, bound the first possible and first sufficient number of independent repeats from 1 through 128. For the primary criterion, run 32,768 new Gaussian averages at the proposed minimum and at its predecessor as a numerical check. This check follows the analytic calculation and has no role in choosing the count. Repeat the analytic calculation for alternative panel lengths as a sensitivity study.

For the 1% prior sensitivity condition we can also integrate the registered decision by Monte Carlo. Exclude counts whose analytic upper bound is below 0.90. At other counts, use fresh cumulative totals of 4,096, 32,768 and 262,144 averages until an exact binomial interval lies entirely on one side of 0.90. Split total numerical error 0.01 over both tails, all three totals, 128 budgets and all nine systems. Stop exploring larger costs once a qualifying count has been established. Report a bracket if the smallest qualifying count is unresolved. These are repeated numerical calculations on simulated data. They do not allow repeated inspection of an actual experiment.

For the secondary synthetic calibration plot, sample 32,768 independent prior predictive datasets for each of the three specified prior vertices, with fixed synthetic pilot centers. Compare the frequency of true events with the average posterior bounds in bins. Use an independent draw set of 16,384 for each fixed artificial control. All methods see the same errors within each paired control.
