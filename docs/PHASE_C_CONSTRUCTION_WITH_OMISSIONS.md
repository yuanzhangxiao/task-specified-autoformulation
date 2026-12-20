# Use training interventions to propose a second equation

20 December 2026. Supplemental development plan. We already know the
device training results, both group diagnostics, the first four single
deletion arms and the earlier simulator fits. The 64 new synthetic command
responses have not been generated. This exercise leaves the [four primary
methods and decisions](PHASE_C_NEW_COMMAND_PLAN.md) fixed.

## Distinct roles of an omission

A forecast experiment removes an event before fitting, then predicts it
without reading the outcome. Here we instead downweight an event to
zero **only while making a shortlist**. The incumbent, normalization,
trajectories and parameter sensitivities all come from the complete
training set. No accuracy estimate comes from these calculations. The
aim is to spend the second nonlinear trial on a distinct alternative that
some portion of the training evidence favors. This differs from requiring
the final model to succeed without informative training data.

## Decision and performance guarantee

Use the same broad menu, admissibility checks, zero starting coefficient
for each new term, full training ranking and six rounds of two nonlinear
fits as in the [earlier search](PHASE_C_FAMILY_SEARCH_PROTOCOL.md).
In a round keep the first full-data term \(a\). Let \(F_j(t)\) be
the minimum local regularized squared loss for adding term \(t\), with
event \(j\) removed. Use the same box, ridge and derivatives, rescaling
the retained event weights to sum to one. Nominate as the second term
a distinct \(b\) maximizing

\[
 G(b)=\frac{1}{n}\sum_j [F_j(a)-F_j(b)]_+ .
\]

For a fixed first choice this exactly minimizes mean local loss if either
of the two terms can be used for each reweighting. Subtracting the mean
of \(\min(F_j(a),F_j(b))\) from the mean of \(F_j(a)\) gives \(G(b)\).
Only an opportunity to explore is measured. Fit each term **on all
events** and keep the best verified full-data model, including the
incumbent. A different equation is never chosen per future trajectory.

For a feasible upper bound \(U\) and lower bound \(L\) from the local
solver, the contribution lies in
\[
 [[L_j(a)-U_j(b)]_+,\ [U_j(a)-L_j(b)]_+].
\]
When the right endpoint is zero we can omit that local solve. The
largest upper score across terms minus the selected lower score bounds
the regret of the second choice for the stated local problem. Report
numerical gaps. This argument uses exact arithmetic. The implementation
uses floating point and numerical feasibility checks. It places no
global bound on the nonlinear fit. When all estimated gains are negligible
relative to the ranking tolerance, keep the full-data runner-up. With
one event also keep the runner-up. Resolve remaining ties by term name.

Use one common trajectory and sensitivity calculation per round. For
\(n\) events, \(T\) total scored knots, \(p\) old free coefficients and
\(K\) additions, the additional projections take
\(O(nT(p^2+pK))\) arithmetic, plus at most \(O(nK)\) box solves
of dimension \(p+1\). Process reweightings sequentially. No extra
nonlinear fit, search for a tuning parameter, or need to refit a starting
graph on each subset. Compare actual work, selected additions, numerical
agreement and full-training error with the conventional two choices.
Apply the unchanged rule to each admitted development system. Freeze all
new forecasts before computing synthetic responses. Any failed runs or
uncertain integrations remain visible. Never use those outcomes to
choose a revision.
