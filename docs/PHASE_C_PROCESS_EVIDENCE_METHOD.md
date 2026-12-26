# Methods addendum for the process experiment

This specifies the additional search before new numerical fitting. The previous development results and the public training curves informed the design, including their fast onsets. Labels, prose and the previous held-out errors cannot enter equation selection. The constructor receives typed relations, the fitted training graphs and the measurement and initialization contract. The comparison is conditional on these models and the bounded grammar.

## What the equations can establish

Separate a public effect from a proposed driver of the effect. If a clause specifies compensation or opposition without specifying who drives the intermediary, keep the extra upstream route as a competing hypothesis. Always check any formal paths, prohibitions, and remaining relations. In particular, a relay between distinct quantities and a return through the measured output are different hypotheses. A negative returning loop with an active input path can counteract an input. A parallel path can also oppose a direct effect. Report the original route and the less restrictive assessment separately. The new findings can require more evidence than the text itself.

* For simultaneous removal require a common process with a positive rate, both participants, a nonnegative hidden stock, and losses in both balances. A missing explicit binding can leave alternative representations unresolved.
* Test the stronger accumulating hypothesis with a signed, leak-free integrator of the measured state that returns to that state. Do not infer the absolute units or unique identity of the hidden coordinate from a successful forecast.
* For compensation verify the existing absolute return, the matched comparison, direction and an active internal path. Match starts and other inputs exactly under common hidden preparation. An unsupported contrast is not evidence that a mechanism is impossible.

## Construction and control

Use the same operations and budget rule in each packet. Retain the original eligibility checks for explicit signed flows. In a triggered search, include edits that remove nonessential sources or damping from a returning state, and shared losses with level, power and bounded factors. Compare reoptimizing existing graphs with proposing new structures. Start from a compatible existing parameterization where available and a fresh scaled start, including failed attempts. Any refits of a previous structure count as such.

Include an observation equation as an alternative to forcing every measured quantity to be a differential state. This addition to the earlier signed flow library is available when a scalar output is to recover under a sustained drive with common preparation and no exclusive relay. In normalized coordinates the class is

\[
 z'=a-b f(y),\quad b>0,\quad z(0)=0,\qquad
 L(y(t))=L(y(0))+z(t)+c[g(u(t))-g(u(0))].
\]

Here \(L\) is identity, log or log odds against a fitted upper level above all training observations. The latter two require a positive output. Try monotone feedback including linear and low-order powers and combinations, and level, saturating and logarithmic input transformations. The equation is a scalar explicit ODE after substitution. The observation has instantaneous input dependence as well as memory. No input derivative, free event parameter or future measurement is used. This model can be inadmissible for a task requiring a differential output or an exclusive relay.

For fixed transformations the training relation

\[
 \Delta L(y) \simeq a\Delta t-b\int f(y)\,dt+c\Delta g(u)
\]

is linear in the gains. Use measured endpoints and quadrature to nominate transformations and starts, then judge each by an uninterrupted simulation. Record the work for this screening separately. At a constant drive, if \(a/b\) is in the interior of the range of increasing \(f\) and \(L\) is increasing, the sign of \(z'\) points toward the unique output equilibrium. The equilibrium is independent of the level of the drive. This argument applies to this family only. It does not imply recovery within an observed time window.

Allocate at most 108 simulation and sensitivity evaluations per start, the same maximum for retained and expanded structures. An auxiliary matched objective uses identical nominations and starts when matched contrasts exist. Average squared error at the observed signed extremum and end in both absolute and control-subtracted views, in training-standard-deviation units. Each intervention gets the same weight across its controls. Give the mean landmark loss and the mean trajectory loss equal weight in this auxiliary fit. Retain the original full trajectory objective for comparing candidates after domain, path, mesh and behavioral audits. Report the extra work and a comparison excluding observation equations. No science-only switch outside the original training band. The alternative equation and any remaining unverified clauses are separate outputs.

## Ordered-input bound

This extends the [identical-input comparison](PHASE_C_JOINT_CONSTRUCTION_RESULTS.md) to ordered input histories. Restrict the claim to exact continuous solutions on their declared convex sign domain, locally Lipschitz rates, admissible gain signs and positive widths. Require equal measured starts, shared hidden preparation, identical clocks and matching other signals through the sample. Order the changed input at every knot up to that sample. Piecewise linear interpolation preserves this order. The code declines this calculation for noisy observations, mismatched clocks, varying preparation or unknown derivative signs. It applies only to the signed differential graphs.

Set the driver sign to \(+1\). Propagate signs along off-diagonal influences from that driver. Fail this sufficient test if a reachable sign is ambiguous or two paths disagree. States outside the reachable subgraph evolve identically by uniqueness. Multiplying each reachable coordinate by its assigned sign makes all off-diagonal partials and driver partials nonnegative. At a hypothetical first crossing, the lower solution's component cannot have a strictly greater derivative when its component first equals the higher one. Applying the argument with a strictly positive perturbation of the upper rate and passing to the limit gives the weak comparison. Diagonal partials are unrestricted.

At one target and time, let \(y\) be the vector of observations across events, signed according to this test. For every ordered pair form a column \(e_i-e_j\) of \(B\), with \(i\) the higher intervention. Every admissible signed prediction satisfies \(B^\top x\ge0\). For any nonnegative \(w\), completing the square yields

\[
 \|x-y\|^2\ \ge\ \inf_v\{\|v-y\|^2-2w^\top B^\top v\}
 =-2y^\top Bw-\|Bw\|^2 .
\]

Use nonnegative least squares to propose \(w\). To prove optimality of the projection, tie the endpoints of its positive edges, replace each component by its exact average and solve for the required net flow on a spanning tree. Verify nonnegative flows and feasibility of all inequalities. These establish stationarity, primal and dual feasibility and complementary slackness. If reconstruction fails, evaluate the dual value in rational arithmetic on the stored numbers and take its maximum with zero. Add over disjoint knots and outputs with the usual NMSE weights. For several driver bounds on the same output take the maximum. This prevents counting one observed error several times. A tight projection is only tight for the order constraints, which relax the ODE. The graph test takes linear time in the reachable adjacency list once signs are known. Comparing all pairs of \(n\) trajectories over \(m\) aligned samples costs \(O(mn^2)\) per signal. Each projection then uses \(n\) rows and up to \(n(n-1)\) columns. The code uses a dense solver for these small cohorts.

A two-grid numerical check does not prove an integration error bound. If a separately certified normalized RMS integration error is at most \(\delta\), the corresponding numerical loss floor is \(\max(0,\sqrt{L}-\delta)^2\). Without such a certificate we use the bound to prioritize graph proposals and flag numerical discrepancies. We do not exclude a fitted result solely on that basis.

## Initialization of a shared loss

For an alternative with \(v=k f(y) z\), \(\dot y=A^\top u-B y-v\) and \(\dot z=C+F y-D z-v\), hold the measured \(y\) at its midpoint on each training interval for initialization only. For fixed \(k,D,f\), the hidden equation is linear. Integrating three unit responses gives \(\int v\,dt\) as a linear combination of \(C,F,z(0)\). Solve for these and \(A,B\) jointly by nonnegative regression on increments. \(F=0\) is a separate simpler hypothesis. This gives a common hidden start and coefficient estimate for fitting the simultaneous ODEs. Also try reversing which participant enters the nonlinearity, with ordinary starts. Rate grids here serve only to propose starting points. The final search treats gains and widths as continuous.

## Protocol details

Two starts per graph. One uses projected, inherited or generic values. The other uses a different generic or rescaled start. Each new fit gets at most 108 sensitivity evaluations, including any ten initial window evaluations for a cold start on a differential graph. When a contrast arm is present, window initialization is unchanged. Full-event fitting uses four RK4 substeps per observation interval, followed by four- and eight-substep audits of up to two distinct feasible points. Both arms use the same simulator and starts. Compare the old ledger, reoptimization of ten distinct eligible graphs ranked by training error, and the additional graph search. If there are fewer distinct structures, match counts at the smaller size. The additional graph search prioritizes fewer missing structural relations, then graphs without a detected order obstruction. It alternates eligible families with extra positions for distinct observation links. These priorities and caps are design choices. They carry no optimal search guarantee. The retained qualitative assessment and the separate forecast remain available even when a refinement fails.
