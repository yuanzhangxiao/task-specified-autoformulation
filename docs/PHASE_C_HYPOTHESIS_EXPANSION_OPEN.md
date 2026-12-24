# Can Qwen propose a new rate without the balance template?

Exploratory follow-up to [the nonlinear loss experiment](PHASE_C_HYPOTHESIS_EXPANSION_LOSS.md),
24 December 2026. Register before sending any requests. All previous
answers and results are known. Keep every prior score and choice intact.

## Comparison

In the previous exercise we explicitly suggested a nonlinear loss. Reuse
every original hypothesis eligible for that experiment. Each has a flat
tangent at the start of a step, declines immediately at shutoff and has a
steady response growing no more than twofold when the step doubles. This
rule is independent of the benchmark, role, names and numerical values.

Supply Qwen the same public text and unedited claim. Retain the same
single hidden state, zero initial deviation, dimensionless units, positive
gain and time scale, temperature, low reasoning, seed 107 and 4,096-token
limit. Ask for the **entire** rate and output as two arithmetic expressions

$$
\tau\dot z=P(x,z,g),\qquad h=H(x,z).
$$

Give no decomposition, hint about loss, list of possible functions,
counterexample, trajectory or feedback. This still supplies the state
count, names of arguments, a restricted mathematical language and the
three measurements. It cannot test unrestricted scientific discovery.
Do not redraw failed, declined or truncated answers.

## What counts

Our main question is whether a complete response independently supplies a
member of the previously suggested family **and satisfies all three
predictions**. For positive amplitudes and all positive gains check the
identities

$$
P(x,z,g)=gP(x,0,1)+P(0,z,1),\qquad H(x,z)=H(0,z).
$$

Use exact arithmetic on a bounded grammar. Require origin, domain,
regularity and strict monotonicity as in the earlier experiment on
$F(x)=P(x,0,1)$, $B(z)=-P(0,z,1)$ and $R(z)=H(0,z)$. Check the
predictions by the same proofs and counterexamples. A positive result
requires the formula as written. Do not add a term, change a sign or
insert an omitted gain.

Record the following separately.

* A response that satisfies the structural identities but misses a
  prediction.
* A mismatch with the experimental interface, a declined response,
  unreadable syntax or a truncated answer.
* Other rate laws. Check for sound independent evidence, such as
  an instantaneous jump, a nonzero starting slope or an exact
  counterexample. Leave unverified answers unresolved. An expression
  outside the tested family may represent a good idea.

For an exact match, look up any identical earlier coupled fits only on
the same graph. If a new law needs fitting, apply the earlier training
and evaluation protocol, preserving the graph and budget and keeping
its decisions separate. Compare with the best of four original options.
This analysis does not choose a method based on validation. The
previously opened validation data are descriptive. No test data.

This is a diagnostic of the origin of a mathematical idea. The tasks
share public roles and a response pattern, the prompts differ in
difficulty, and the automatic proof can leave genuine alternatives
unresolved. Report counts with these limits, including failures.
