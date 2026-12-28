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

### Planning before the true sensor mean is available

Seeing the difference between the expected and realized counts motivates one final planning control. An expected trace can be too optimistic. Make a separate input with the frozen predictions, measurement link, positions, rival traces and only the 12 pilot readings. Run the planner with this input alone. This is a retrospective reconstruction of the information available to a planner. The archived responses are already known to the investigators.

Use the original three prior weightings as possible distributions for a future sensor mean. At each weighting draw 16,384 independent means conditional on satisfying the measurement claim. Bound the rejection sampler at 128 attempts per requested draw in aggregate. Report unresolved if the conditional experiment cannot be populated. Compare budgets of 1, 2, 4, 8, 16, 32 and 64 independent repeats, sharing means and noise draws between budgets. Estimate detection conditional on the claim, plus bounds on the unconditional probability of endorsement. Use a total two-sided binomial simulation error of 0.01 over the nine cases, prior vertices, seven counts and two decisions. Look for 90% conditional detection under all base weightings. The additional 1% sensitivity criterion changes the decision, while future means still follow the base priors. This control is separate from the main study and does not choose the reported budgets after seeing a response.

### Sensitivity to competing explanations

The original report tests the linear combination of current public channels and clock plus any frozen competing solutions. Repeat the clean comparison with two more rival spaces. One adds all products of two current columns including squares. The other adds one lag of the public signals within each event, retaining the clock. At the initial position use the initial values again. Equivalently add the backward change of each signal. The two spaces are separate rivals. Compare the best fit of each space and its transfer from the original pilot where identifiable. Keep the same positions, physical tolerance, participants and original rivals. Withhold on saturation or numerical ambiguity. This tests specificity against new explanations. It does not set a new primary threshold or assume any measurement at a later time in an event.

The integer count study left one bracket open at the 1% robustness setting. Resolve any still undecided counts with an independent fixed total of 2,097,152 fresh simulated experiments per open count. Use two-sided exact binomial intervals splitting 0.001 over the open counts only. The new numerical confidence is conditional on the selection of open counts. A conservative simultaneous error allowance for the old and new integration results together is 0.011. Leave the original bracket intact in the initial report.

### Can better timing distinguish the additional rivals?

The expanded comparison left two distinctive traces on the 24 positions and three on the complete grid. In one final sensitivity study keep the four pilot schedules, the remaining twelve schedules and the five allowed time fractions. Prespecify three separate experiments.

1. Use the primary two times with all the additional rivals.
2. Maximize the same minimum separation over the ten pairs including all those rivals in the design. Keep the count of readings fixed for the clean comparison.
3. Measure at every one of the five fractions on each event.

Generate the designs from the locked forecasts, clock and public observations only. Compare each design with the complete-grid outcome. The assessed positions differ, so a more favorable result is evidence about those times only. For each alternative, calculate the main integer power bracket on the archived mean. Keep the original mixture on response means with centers determined by the original pilot maps at each new location. Add both expanded spaces to the tested event only. This isolates a change in the question and avoids estimating unidentifiable quadratic coefficients from the pilot. It does not assume that the working prior puts high probability on the new alternatives. Keep the primary statistical guard and threshold. Do not select whichever design yields endorsement after seeing the sensor.
