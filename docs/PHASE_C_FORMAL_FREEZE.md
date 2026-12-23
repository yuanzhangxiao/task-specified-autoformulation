# Phase C method and evaluation freeze

23 December 2026 · Milestone 1 · Protocol `formal-open-loop-1`

**The primary method receives a supplied formal task and all training events.**
It constructs, fits and revises one recommendation per presentation, with an
ordered list of numerical fallbacks. The model and its parameters stay fixed
when the method receives a forecast request. We registered this version after
development on the training suite and before official evaluation. The
numbers below measure training reproduction.

[Registration](../configs/phase_c_formal_evaluation_v1.json) ·
[Formal tasks](PHASE_C_FORMAL_TASKS.md) ·
[Training results](PHASE_C_FORMAL_TASK_RESULTS.md) ·
[Evaluation code](../scripts/formal_evaluation) ·
[Replay instructions](PHASE_C_FORMAL_EVALUATION.md)

## What is fixed

- The [catalog](../configs/phase_c_formal_tasks_v1.json) attaches a reviewed
  interpretation to each of 18 public documents covering 28 presentations.
  It supplies roles, initialization, domains and mechanism predicates.
  The document digest identifies the supplied interpretation. A new task
  needs its own formal statement. This condition measures performance
  conditional on the interpretation. It makes no claim about understanding
  arbitrary prose.
- The [compiler](../scripts/formal_tasks/positions.py) gives numerical code
  the declared roles, channels numbered in declaration order, allowed
  histories and training rows. The public binding is reversible. The search
  receives no task label, simulator equations, external predictions,
  hand-selected contrast or time. The compiler verifies invariance to
  spelling and mapping order. In the earlier independent renaming control,
  all 28 decisions and 408 forecasts agreed. Changing the declared order
  can still change a tie or initialization.
- The source for construction, fitting and simulation is commit
  `528de3e0ba0edaa6f777313ca339d9b82367ad38`. The [freeze step](../scripts/formal_evaluation/freeze.py)
  recompiles the supplied tasks, checks decisions, graph receipts, fitted
  scales, individual slot costs and archive identities. It records the
  numerical environment, source identities, evaluator, rules and exact
  fallback lists in `method.json`. The method digest below pins this file
  and the archive. A different method requires its own registration.
- We use the [combined revision policy](../scripts/protected_rehearsal/connected.py)
  on all 28 presentations. In this primary condition, expansion uses the
  deterministic search, with zero LLM requests and zero extra passes for
  residual feature errors. No response cache enters the primary.

## One procedure with bounded mathematical coverage

[Formal predicates](../src/autoformalism/research/formal_contract.py) select
the mathematical representation. The same predicate in another domain
takes the same route. A **specialized solver** here includes a way to
generate equations and fit their coefficients. Several routes can share the
same ODE integrator. A shared integrator alone would not make the same
models available to all routes.

| Information in the formal task | Presentations | Search assumption or decision |
|---|---:|---|
| Input paths, memory or regulated removal | 18 | Search systems of coupled equations. Realize requested memory through a separate differential state. Treat a supplied baseline removal as additive where applicable. |
| Balance with known roles | 2 | Use the declared transport, exchange and internal source roles to construct a scalar balance. |
| Balance with unassigned roles | 2 | Search assignments of signals to the balance roles as well as coefficients. |
| Persistent feedback with common preparation | 2 | Search supported feedback and oscillatory dynamics for a driven observation. |
| Storage with an upstream connection | 2 | Couple the local balance to one upstream store through a shared flow. |
| Isolated storage | 2 | Use the local balance and exclude effects of disconnected stores. |

These interfaces have explicit limits. For example, the feedback interface
accepts one driver and one target without auxiliary histories. The balance
interface with declared roles expects three distinct input roles. The
coupled system accepts at most one regulated removal. The [task validator](../src/autoformalism/research/formal_task.py)
rejects unsupported combinations before fitting. The forecast commitment
applies to the registered tasks.

For example, a transfer model can use
\(A_1\dot h_1=q_1-f_1,\ A_2\dot h_2=q_2+f_1-f_2\).
The cancellation of \(f_1\) in the total balance comes from the chosen
representation. The data can help choose an outlet law. Replacing a scalar
function cannot by itself create a second upstream store. The register
distinguishes required paths from stronger assumptions introduced by the
search. We developed these families on this suite. Their reuse outside
these classes remains an empirical question.

### How far can a language model expand the family?

The [optional prompt](../scripts/coupled_revision/suggest.py) requests three
expressions for a scalar operation \(F(T)\), possibly with a shape parameter.
It allows new compositions. The runtime selects an equation, signals and
an argument from up to 18 templates, including \(aX+bY\), \(aXY\) and
\(aX/(1+b^2Y^2)\). It checks expression structure, domain and numerical
support, fits a gain and can refit existing coefficients. It never runs
generated code. See the [operator checks](../scripts/coupled_revision/operators.py)
and [trajectory-based ranking](../scripts/coupled_revision/rank.py).

A software check on \(T=X\in[-1,1]\) illustrates three distinct outcomes.

| Suggested expression | Continuous implementation |
|---|---|
| \(\tanh(T)\exp(-T^2)\) | A composition outside the starting list. Both numerical and symbolic paths gave 0.359897204 at \(T=0.5\). |
| \(\log(2+T)\) compared with \(\log T\) | The shifted version is admissible. The second expression fails the positive-argument check. The runtime centers the operation at zero. |
| \(\Gamma(2+T)\) | Well-defined over this interval. The current continuous backend lacks that operation. |

These probes test software behavior. They are not experimental LLM replies.
For the primary equation expansion, 41 **candidate expressions** were
screened at each of 56 sites or rounds. Four involved unavailable continuous
operations and five yielded no usable setting there. Screening, eligibility,
being shortlisted and being fitted are separate counts. A richer proposer
can enlarge the menu within the execution language. New primitives, state
construction rules and fitting methods can still require implementation.

## Search, costs and stopping

The [graph search](PHASE_C_FULL_TRAINING_REHEARSAL.md),
[protected revision](PHASE_C_PROTECTED_REHEARSAL_PLAN.md) and
[response recovery](PHASE_C_JOINT_RESPONSE_PLAN.md) are sequential. The
executable version above fixes the route-specific budgets and random starts.

1. Construct with all training trajectories. Where applicable, enforce
   path and domain obligations, exclude contradicted candidates by necessary
   conditions and retain the recorded recovery alternatives. The bounded
   [graph pool](../scripts/graph_release/pool.py) has width 24, two seeds,
   four edits, four solutions and a 1,024-node limit. The [protected fit](../scripts/graph_release/protected.py)
   has a two-parent limit and a 1,500-call setting. Other routes have their
   own caps. For example, the signed feedback search compares unchanged,
   broad and staged proposals with six rounds of up to two fits at 180
   residual calls per fit. These limits apply only to the indicated steps.
2. On a supported coupled model, try up to eight coefficient refits in
   groups of two, three and three. Use independently checked checkpoints.
   Protect earlier successes. Unsupported models retain their earlier
   recommendation and remain in the evaluation.
3. Try two rounds of up to three equation additions each. Rank changes
   against residuals after removing directions available to coefficient
   refits. Rescreen after the first round. Keep the no-change option.
   Given the minimum eligible loss \(b\), compare candidates within
   \(b+\max(10^{-4},0.05b)\). Minimize added states, edges, terms and
   operations lexicographically, then loss, then stable order. This is a
   local simplicity preference.
4. For a remaining informative response error, prioritize a failed rare
   intervention, then largest waveform RMSE in training SD units, then input,
   target and event order. Up to two focused refits are possible. A
   successful refit ends recovery. Otherwise evaluate **all** shortlisted
   legal graph edits, at most four. A direct connection, a filtered signal,
   their difference or both routes can qualify. Choose the simplest
   qualifying repair in the loss band, or keep the incumbent. Require the
   nominated contrast to pass on both grids and preserve prior successes.
   On each grid the extra allowed loss over its incumbent \(a\) is at
   most \(\min(10^{-4},0.05a)\) plus roundoff. This tighter safeguard
   serves a different purpose from the simplicity band.
5. Each of the at most 20 post-construction attempts permits up to 36
   optimizer evaluations and three checkpoint audits. Integration,
   ranking, sensitivity calculations and initial construction are
   additional work. The training run used 479 slots, 475 attempts with
   calls, 7,979 optimizer evaluations and 878 checkpoint audits in this
   stage. There is no continuation until every feature passes.

## Registered evaluation

Let \(s_{vy}\) be the population standard deviation of **all** training
samples, including starts, for output \(y\) in presentation \(v\).
For event \(e\) with \(n_e\) observations, compute

\[
L_{vey}=\frac{1}{n_e-1}\sum_{i=1}^{n_e-1}
\left(\frac{\hat y_{vei}-y_{vei}}{s_{vy}}\right)^2,\quad
L=\operatorname{mean}_{v}\operatorname{mean}_{e\mid v}
\operatorname{mean}_{y\mid v} L_{vey}.
\]

- Forecast every scheduled event open loop. Use measured starts only,
  declared fixed information, allowed input and auxiliary histories
  and the scheduled clock. No coefficient updates or inferred initials
  from later samples. If an auxiliary trajectory is supplied, the forecast
  is conditional on its availability. Numerical predictions may proceed
  with unresolved scientific evidence.
- Commit the entire roster and all predictions before scoring. Use a
  fallback only after numerical failure, in the frozen order ending in
  persistence. Include it in the score and report it. Mismatched digests,
  changed code, bad roles, unbound inputs and incomplete receipts halt
  evaluation. An exhausted numerical chain is an explicit failure. For
  zero training variance or a nonfinite loss, withhold the affected NMSE.
  A missing event score makes the affected higher means undefined. Keep
  the counts and raw RMSE where defined. Never drop a difficult event
  from the headline mean.
- The primary mean weights 28 presentations equally. Secondary analyses
  give equal weight to each of 16 numerical training panels and, separately,
  to each event. The panel grouping is fixed from training. Do not treat
  aliases, time samples or overlapping responses as independent experiments.
  Report target RMSE in original units, errors at the first observation
  separately, coverage, worst events, numerical substitutions, complete
  features, individual criteria and matched input responses. Report
  changing auxiliaries and whether a fallback changed the model in a pair.
  Such differences need qualification before interpreting a response as
  attributable to one input.
- **Scientific interpretation.** A graph path is a structural property.
  A successful fit does not prove a causal mechanism. All 28 task packets
  lack a usable observation-error contract, so the evidence judgments
  remain unresolved. A separate probabilistic study would require a
  declared likelihood, for example known per-target Gaussian error scales,
  conditional independence of post-start errors, and conditioning on
  reliable starts and inputs. If these quantities are uncertain, model
  them explicitly. Specify discrepancy, competing families, priors and
  data reserved for assessment before computing posterior claims. Do not
  infer a noise scale from these training residuals alone.

## Planned comparisons

The [machine-readable list](../configs/phase_c_formal_evaluation_v1.json)
identifies the following controls. This registration freezes the primary.
A comparison requiring a new fit must have its own sealed model archive,
resource account and training replay before scoring any new outcomes.
Do not choose the best arm separately for each presentation.

| Question | Change from the primary | Main measurement |
|---|---|---|
| Do provable exclusions save work? | Disable early exclusion where applicable, keep the same bounded candidate universe and final checks. | Compare accepted sets and best loss on exhaustible cases. Count fits and verification time. |
| What does revision add? | Retain the constructed parent before protected revision. | Paired errors, features, contrasts and complexity. |
| Can refitting suffice? | Keep the same structure and grant the refit control the same upper budget. | Paired error and evaluation counts. |
| What do trajectory protections cost? | Remove feature-retention checks only. Keep graph, numerical and input-response checks. | Newly lost features and score changes. |
| What does 20B add? | Compare deterministic, 20B and combined expansion at identical available sites with the same fit limits. Record proposal prompts, cache, seeds, invalid replies and generation cost separately. | Usable proposals, supported sites, coupled forecast errors, computation and complexity. |
| Is another pass warranted? | Permit one additional bounded feature-directed pass, reporting its incremental work. | Feature gains and regressions, complexity and error. |

Preserve the same requests, normalization, failure accounting and split
boundaries. Show where a control does not apply. Report paired results on
common eligible cases alongside the full roster with the recorded default
behavior. Use the [paper experiment ledger](PHASE_C_PAPER_ABLATIONS.md)
for separate interpretation, family coverage and robustness studies.

## Training-only verification

| Quantity | Result |
|---|---:|
| Presentations / distinct numerical panels | 28 / 16 |
| Forecasts / failed / numerical fallback | 408 / 0 / 0 |
| Target histories / samples / scored samples | 600 / 194,040 / 193,440 |
| Mean NMSE from constructed parent to frozen result | 0.009981 → 0.008911 |
| Equal-panel mean / equal-event mean | 0.007804 / 0.009778 |
| Complete features / individual criteria passed | 1,679 of 2,103 / 2,932 of 3,787 |
| Informative comparisons passed / rare designated responses passed | 2,165 of 2,308 / 5 of 8 |
| Structural paths represented / scientific judgments unresolved | 28 / 28 |

The change is 10.7% relative to the parent, about 0.065% relative to the
earlier rehearsal. Four events worsened materially relative to the parent.
The named T2-easy intervention remains a documented miss. The
[independent scorer](../scripts/orion_freeze_audit.py) reconstructed
training errors and the forward replay agreed on every prediction receipt.
It uses the same numerical engine. All 520 histories constrained to match
their starts did so. Of the other 80, 64 algebraic disposal predictions
differed by more than \(10^{-8}\) at time zero, up to 0.539013 in the
original units. The evaluator retains those residuals.

The [training verification](../scripts/verify_formal_evaluation.py) checked
every saved sample, per-target loss, shape criterion and input comparison.
A separate deployment with the code, models and input-only schedules
reproduced the prediction file byte for byte. Resuming the four-worker
run with a single worker reproduced all scoring files. A voltage example
outside the catalog also reproduced four forecasts and 164 samples under
the same interface. In a separate software check, forcing failure of the
primary on this example gave four recorded parent forecasts. Forcing
failure of every route except persistence gave four recorded persistence
forecasts. Exhausting all routes gave four explicit failures and an
undefined mean. These checks do not measure out-of-sample accuracy.

## External commitments

These are canonical JSON record identifiers except where a file hash is
specified. Record identifiers omit the record's own `artifact_sha256`.
Retain these values separately from exported files.

| Object | SHA-256 |
|---|---|
| Task catalog file | `ace90604aa18fd59bb3601bf05d16a06d57b3f965a813f9ecefe5c0420e12e63` |
| Registration file | `06f20d09c86933a61dc9e05d713a778cdce81a364df9a45dcfb9146597d2d644` |
| Primary method | `0019551efd9c3ad9e685eea692118e2fc7546fb3445093dd8516081b39af43a1` |
| MODELS.zip file | `9ea3d88f3dc13f9095def480e7b443b35f401c6785575a85fe89a8a2baebf451` |
| Training request | `86d20714ac7f538b8b592823600c855bd6aeeca6019af9ac5c47e88609e84591` |
| Training key | `ec83da10064996e769c016baca65cd2d299f2a79727ced220dd742799ab933b4` |
| Predictions | `9a3bcbba99832fc97017d9cca3657c37c10dbe66d50c72ee2ba94110353c37fc` |
| Training score | `1e61bf2261d12dfa6dc2406ff3be782fc5b71702a050b7f71f81b3bbcfa25251` |
| Training verification | `70905de25a3388257ca9c05181867fac3be97c22d94ea90d34b9f45b8f50117b` |
