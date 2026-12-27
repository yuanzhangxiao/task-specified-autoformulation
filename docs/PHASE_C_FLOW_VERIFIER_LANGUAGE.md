# A verifier for mechanisms in fitted equations

27 December 2026 · [Study and results](PHASE_C_FLOW_VERIFIER_RESULTS.md) · [Initial protocol](PHASE_C_FLOW_VERIFIER_PLAN.md)

## The decision being made

A scientist can ask two distinct questions. Does this fitted model contain a particular process? Does the evidence establish that the real system uses that process? This verifier addresses the first question. It also checks selected observable consequences against training measurements. Equivalent descriptions, physical identification of a hidden state and uniqueness of the underlying mechanism remain separate issues.

Every requirement may be supported, contradicted or unresolved. Required properties and prohibitions are binding. Optional hypotheses appear in the evidence with no effect on ranking. The public graph obligations remain in force. For a prohibition, positive evidence of the prohibited property conflicts. Failure to find a witness is usually inconclusive. Only a sufficient exclusion can support the prohibition.

A binary compliance indicator counts **only** full support. Keep three distinct reasons for a zero.

| Reason | Example | Implication |
|---|---|---|
| Conflict | A second, active transfer reaches the target directly despite an exclusive staging requirement. | Reject this candidate for that requirement. |
| Unresolved test | The trajectory returns, but a numerical comparison fails to establish which state produced the return. | Withhold endorsement. Seek a stronger calculation or more evidence. |
| Incomplete reading | A pathway is present, but its intermediate is required to represent a particular substance. | Record what the test established. The remaining words still need an interpretation or independent evidence. |

## What is supplied

The verifier receives public training events, public channel and initialization roles, a measurement law, a structured interpretation of the mechanism statements, and competing fitted equations in the existing restricted mathematical representation. It never needs the generating equations, previous scientific scores or a table of system names. The reading is an input. Its semantic accuracy is not established by a schema check.

Each line is anchored to its exact public bullet. Every bullet needs its own entry, even if it only lists what remains unexpressed. The reader binds names to the public aliases. The following example describes a hypothetical line at `L5`.

```json
{
  "L5": {
    "quote": "All transfers driven by the command must pass through an evolving intermediate before entering the reservoir.",
    "claims": [
      {"role":"required","kind":"exclusive_production","source":"u1","target":"y1","actor":"internal"}
    ],
    "size": "none",
    "remaining": [],
    "explanation": "Only the specified inflow is subject to the delay."
  }
}
```

Here `internal` ranges over other dynamic participants, measured or hidden. A role such as `y2` restricts the witness to that observed participant. A latent proxy for a named measured variable cannot replace it. `none` is used for claims without an intermediate. The common variable is bound **inside** each compound predicate. The language does not implicitly bind arbitrary roles across different bullets.

| Predicate | Question |
|---|---|
| `path`, `negative_path`, `weakening` | Is there an active connection, a negative route, or evidence that a sustained change opposes itself? |
| `route_via` | Is the same participant on both ordered legs, with evidence of activity together? |
| `gain_via` | Does each leg increase its endpoint? A positive product of two negative signs is insufficient. |
| `removal_via` | Does the target affect a participant which in turn exerts a negative effect on the target? This test alone cannot distinguish removal from suppressed production. |
| `common_loss` | Does one declared, active rate consume both stocks? |
| `accumulated_opposition` | Does an accumulating state itself provide an opposing path? |
| `exclusive_production` | Is at least one specified production flow established, with every eligible transfer passing through the required stage? |
| `opposing_recovery` | Does one evolving state demonstrably help the measured output return across the matched steps? |

An ungrounded coordinate can be reflected by changing its sign and the signs of both adjacent equations. The tests therefore withhold sign-specific claims that depend on orienting such a coordinate. An established route can still be reported. For hidden-only routes the existing intervention check is required where applicable. Feedback that would need a repeated vertex before reaching the endpoint can leave an ordered route unresolved.

## How to check an exclusive flow

A rule forbidding **any** path from an input to the target outside an intermediate already existed. For a flow rule, first distinguish the operation affected by the input.

Let $v=uD$ transfer a quantity from $D$ to $Z$, and $w=Z$ transfer it from $Z$ to $T$. Assume nonnegative stocks, a nonnegative command and active rates. The three controlled examples share the same mediated path.

| Example | Equations | Finding for mediated production |
|---|---|---|
| x18 | $\dot D=-v,\ \dot Z=v-w,\ \dot T=w$ | Supported |
| x19 | Add $-v/4$ to $\dot D$ and $+v/4$ to $\dot T$ as a second transfer. | Conflict from direct production |
| x20 | Add only $-uT/4$ to $\dot T$. | Supported. The input also changes clearance. |

Both x19 and x20 have a direct input edge. They require opposite judgments. A positive path can likewise reflect two reductions in clearance with no flow into the target.

1. Use shared rate indices, signed stoichiometric effects, factors and domains to identify possible donor-to-recipient transfers. A jointly certified nonnegative domain can include zero-start states by the [boundary test](PHASE_C_FLOW_DOMAINS.md).
2. Start from every eligible input-scaled donor loss paired with an entry. Check all possible routes to the endpoint, including possible untied entries. Require simultaneous activity along the confirmed transfer legs after summing the contributions to the equations.
3. An established direct entry or a confirmed bypass of a required named participant conflicts. A plausible bypass with uncertain identity blocks endorsement. Require positive evidence of an actual mediated transfer. A disconnected, missing or ambiguous process cannot pass by vacuity.

This test is relative to the typed transfer representation. Two copies of a negative term and one shared negative process can yield identical derivatives. For example, $\dot x=u-xy,\ \dot y=-xy$ can be encoded using one common loss or two unrelated losses. Only the first establishes a declared common process. Trajectories cannot distinguish those encodings.

## Who produced the return?

Find controlled changes in a supplied input using the common preparation, measured starts and input histories. Only use actual sampled times shared by the changed event and control. Look for a dominant signed excursion followed by movement back toward the starting level in the raw response and in its difference from the control. Missing controls and ambiguous signs have their own outcomes.

For $\dot x=F(x,u),\ y=H(x,u)$ replay the changed event while replacing one state at every integration substep by its matched control value. Keep the rest of the dynamics and the observation map active. Compare this with the unmodified response at its fitted peak and end. The opposing contribution must strengthen, and must reduce both endpoint departures by a numerically resolved amount. Require one state across steps. Taking a different successful state on each step would answer a weaker question. Numerical sensitivity can leave the result open. The [observation map extension](PHASE_C_FLOW_READOUT_ADDENDUM.md) and [solver check](PHASE_C_FLOW_SENSITIVITY.md) describe the comparison.

## Quantitative statements

The optional `limits` input accepts a list of closed intervals. For example, `{"target":"y1","feature":"recovery","lower":0.5,"upper":1.0,"role":"optional"}` requests a diagnostic. Allowed features are `peak`, `time` and `recovery`. A required interval applies on every measured event of that target. A forbidden interval reverses the inclusion decision. Record the status of the fitted trajectory and the compatibility of the observations separately. The term “toward” supplies no specific lower bound.

At measured times let $d_j$ be departure from the exact start. Given simultaneous radii $r$, put $\ell_j=\max(0,|d_j|-r)$ and $h_j=|d_j|+r$. The peak magnitude belongs to $[\max_j\ell_j,\max_j h_j]$. Candidate maximizing times are the actual times with $h_j\geq\max_k\ell_k$. This set need not be an interval. When the lower peak bound is positive, the recovered fraction $1-|d_n|/\max_j|d_j|$ lies in

\[
\left[1-\frac{h_n}{\max(h_n,\max_{j<n}\ell_j)},\quad
      1-\frac{\ell_n}{\max(\ell_n,\max_{j<n}h_j)}\right].
\]

The endpoints follow by monotonicity in the final and previous magnitudes. A peak indistinguishable from zero leaves its time and fractional recovery open. The projection preserves simultaneous coverage of the measured signal. It says nothing about unmeasured extrema between samples.

For a family of $N$ noisy quantities, use the two-sided Gaussian multiplier $\Phi^{-1}(1-0.05/(2N))$. The union bound controls the probability of any excluded true value at 5% under the stated measurement model. It does not require independent comparisons. The variance of a contrast does use the declared independent errors of the contributing observations. Direct levels and matched contrasts have separate error budgets. These are measurement intervals, with no guarantee of mechanism identification, posterior probability or forecast generalization.

## Applying the verifier to another task

Use `scripts.flow_verifier.engine.assess(training, trials, reading, law, limits=...)` or the one-packet CLI. The CLI takes the existing public packet format with a sealed `train.json`, `observation.json`, `task.json` and `proposer_prompt.txt`. The task must have the supported public roles and mechanism section. It accepts fitted rate models and the existing scalar observation links. No free-form code or executable expression is accepted.

```python
from scripts.flow_verifier.public import fitted

request = {
    "version": 1,
    "packet": packet.name,
    "reading": reading,
    "limits": [],
    "trials": {key: fitted(trial) for key, trial in eligible_fits.items()},
}
```

Serialize the request as JSON. Each trial supplies its typed `option`, fitted `theta`, `edges`, `issues` and training `loss`. The evaluator recomputes active edges and loss. The pool and all inputs are fixed for a run. Reusing a destination with different inputs fails.

```bash
export PYTHONPATH=src:.
python -m scripts.flow_verifier.public "$packet" "$request" "$destination"
python -m scripts.flow_verifier.public "$packet" "$request" "$destination" --verify
```

`assessment.json` contains per-model evidence, missing parts of the reading, both selection outcomes and the separately reported provisional choice. The CLI calibrates simultaneous bounds within this task. The multi-pool study uses joint cutoffs fixed before inspecting individual candidate responses. For a small standalone example see [the driven oscillator test](../tests/test_flow_verifier_public.py).
