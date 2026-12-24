# Can a nonlinear removal rate recover a missing response?

Secondary T2 development diagnostic, 24 December 2026. The
[registered family comparison](PHASE_C_HYPOTHESIS_EXPANSION_DESIGN.md)
stays unchanged. This question arose after inspecting the original
responses, the deterministic control, and a first completed direct-mode
batch of the paired prompt study. Register this experiment separately
before querying its two conditions. No new test data. Do not pool against
the earlier success rate.

## Eligibility and scope

Take every complete original first-round individual claim excluded by
the [small-step argument](PHASE_C_HYPOTHESIS_EXPANSION_CERTIFICATE.md)
but permitted if removal can be nonlinear. The combination is a flat
initial tangent, immediate decline at shutoff, and a steady response to
doubling the input at most twice the original. The rule acts on predicted
properties alone. It uses no task identity, channel names, numerical
observations or selected time windows.

Allow one hidden state with $\tau\dot z=gF(x)-B(z)$ and $h=R(z)$.
The constructor supplies this broader form. Qwen writes each of
the three functions. Retain the bounded arithmetic grammar, odd extension,
positive gain and time constant, zero initial deviations for the
isolated test, and requirements for every positive amplitude and
duration. Require $F,B,R$ to start at zero with positive derivative
on the positive half-line, and require $B$ to be unbounded. Equations
must preserve the three original predictions. The number and
interpretation of physical stages in the prose are **not** tested.
A model matching the predictions may omit a named process.

## Mathematical motivation

If $F(x)\sim c x^p$, $R(z)\sim d z^q$, $B(z)\sim e z^r$ near
zero with positive leading coefficients, a flat onset requires $q\ge2$.
After a finite positive pulse the state is positive and decreasing.
At equilibrium $B(z)=gF(x)$ and hence $h\propto x^{pq/r}$ to
leading order near zero. The doubling ratio tends to $2^{pq/r}$.
Thus $pq\le r$ is necessary for an increase at most twofold at every
amplitude. Exact doubling needs $pq=r$. This argument identifies
a property of a missing term, independently of the application.

For the deterministic comparison, take $B(v)=R(v)=v^2$ on magnitudes.
Then $h_\infty=gF(x)$. Choose $F(v)=v$ for exact doubling and
$F(v)=v/(1+v)$ for less than doubling. This is a constructive witness
for every eligible pattern. The post-pulse memory here decays
algebraically. Generalization of this choice to real systems is open.

## Experiment

Supply the same public role and unchanged hypothesis as before. Make
one request for each distinct eligible input in each condition. Use
the same model, low reasoning, 4,096-token cap, temperature 0.7, seed 107,
same output schema and interleaved order. The plain prompt states the
equation class and constraints. The guided prompt adds the leading-power
argument above without a worked equation. Neither sees an answer,
trajectory or score. Report counts by unique input and slot, failures,
explicit contradictions and unresolved proofs.

Check regularity with exact arithmetic. Prove doubling from the
relationship between $R$ and $B$ and the growth of $F$ when possible.
A rational amplitude, gain and state bound, or a contradictory
limiting exponent, may disprove a universal prediction. Inconclusive
proofs do not count. Distinguish genuinely different formulas from
rescaling of gain, time or the latent state.

Fit each certified law once on each linked graph receiving it, in the
same normalized units and with the same two-parameter training budget
as the primary comparison. Include the deterministic witness. Preserve
every old effective initial value via $R^{-1}$ when possible. Keep
every other equation fixed. Use only training data to decide whether to
replace the best of the original four equations, preferring the original
in numerical ties. Issue forecasts before scoring previously studied
development validation. Distinguish the eight frozen graphs and five
additional graphs, and mark graphs lacking an eligible claim. No
change to the primary cohort, input data or frozen recommendations.
