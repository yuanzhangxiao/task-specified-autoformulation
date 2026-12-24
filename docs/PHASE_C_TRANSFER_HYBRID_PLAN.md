# Milestone A · Does an LLM improve a fixed-budget search for hidden dynamics?

24 December 2026. Prospective transfer study following cf88cda0. Record this
plan before generating systems, inspecting responses or fitting. The samples
and the physical devices are new to this project. We cannot establish which
public material Qwen saw in pretraining. Leave the official Phase C freeze
and all earlier evaluations alone.

## What changes across arms

For one real-valued output with one or more supplied input histories, build a
continuous-time model with hidden states from scratch. Use the portable graph
interface, the bounded mathematical reader, and one common numerical policy.
This studies the graph and equation proposals within a shared input–output
ODE family. It does not run the specialized solvers used for the 28 formal
tasks. No model receives a reference equation, family tag, dataset key,
measured future output, hand-picked contrast or a previously fitted model.

* **D**. Use deterministic graph nominations and the fixed mathematical menu.
* **L**. Replace up to two of six invitations per round by Qwen-nominated
  hidden pathways. These are hypotheses about a driver, a latent response
  and a measurable consequence. The runtime realizes each mechanism,
  determines its transfer function and estimates its coefficients.
* **LF**. Reuse the exact same state responses. A second call suggests
  analytic unary functions for these proposals. The algorithm controls
  their arguments, positions before or after the state, scales, admissibility,
  fitting and selection. Compete with the ordinary functions on each route.
  Keep the first four numerical invitations each round. In both hybrids fill
  missing or redundant slots by numerical rank. Never add fitting slots.

Use Qwen3.8-27B at the revision pinned by the previous study. Use two
guided, direct decoding draws, seeds 617 and 829, temperature 0.7, 1536
completion tokens per request. Each call sees the public description,
anonymous channel indices and generic summaries from the estimation subset
of training. The second may see the validated state proposals. Use at most
three distinct nominations per reply and two formulas per nomination.
Do not execute model text. Reject malformed records, unknown dependencies,
unsupported expressions and unsafe numerical behavior. Cache before reuse,
log unsuccessful calls, preserve both seeds and never select a seed by
performance. A transport failure before generation can be resumed with
identical payloads. A completed poor answer is final.

## Two separate evaluation populations

**Six independent physical data sources.** Use only the estimation portions
defined by the [official loader](https://github.com/MaartenSchoukens/nonlinear_benchmarks/blob/master/nonlinear_benchmarks/benchmarks.py)
of [Nonlinear Benchmarks](https://www.nonlinearbenchmark.org/benchmarks).
The loader reference SHA-256 is
`cf6749f3e1c34df5686ee4a1e2ec0909ad5c04fd8efefd64c18674cc2f61ee0b`.
We use an internal transfer split, with no leaderboard claim. Archive
addresses, hashes and public task briefs are in the data adapter. Archives
can package multiple splits. Discard official test rows in the adapter,
before constructing any study input. Do not redistribute raw records.

| Device | Available estimation data | Outer reserve |
|---|---|---|
| Cascaded tanks | Pump command and level, 1024 readings | Last quarter as a continuation |
| Coupled electric drives | First 400 readings of each amplitude | Higher-amplitude record |
| Electromechanical positioner | Estimation record of force and position | Last quarter as a continuation |
| Silverbox | First seven full multisine realizations entirely inside the loader's training range | Last two realizations |
| Parallel Wiener–Hammerstein device | First period of 20 realizations at each of five amplitudes | Last five per amplitude |
| Fine steering mirror | First period, six realizations per amplitude at three amplitudes, all three outputs separately | Last two per amplitude |

For the three multi-period sources take the first 1024 samples of each
specified realization to bound the numerical workload. Use the original
sampling intervals. No filtering or resampling based on the target.
For continuations propagate from the start of the original command record
without resetting at the split. The internal selection portion uses the
last quarter of training rows for a single training record or the last
quarter (rounded up) of training events in each group of several records,
always retaining at least one fitting event. Count the mirror once.
The electromechanical measurements are closed loop. Forecasting conditional
on the recorded command does not establish a causal effect.

**48 simulated systems.** Use the first fixed draw, with parameters,
schedules and roles randomized separately from Qwen. Keep the random seed
and simulator separate from search. Include 16 systems within the initial
family and 16 with comparable graphs but an additional static law outside
the initial single-term vocabulary. Include 16 new parameter and command
draws from the four nonlinear system types of the pre-existing independent
Orion simulator. These last system types are familiar to the project.
Do not imply that a composite of terms cannot approximate a missing law.
Vary inactive inputs, orders, gains and time scales. Include previously
unseen combinations and amplitudes. The simulator can use an analytical
solution or an independent high-accuracy numerical solver. Give no hidden
state or equation information to the runtime. Use entire held-out events.
Report results by stratum. Do not pool these systems with measured devices.

## Common fitting algorithm and budget

Scale inputs on estimation data. Use a shared intercept, known commands
only, and causal zero-start latent modes under piecewise constant forcing.
Permitted drivers are a level or a sum, difference or product of two levels.
The common state library permits an instantaneous link, accumulation,
first-order lag, two-stage lag, transient difference, and damped oscillatory
modes. Its fixed scalar maps include linear, quadratic, cubic, tanh, sine
and signed saturation. A public role is a suggestion. Only graph facts,
checked expressions and measurements can influence numerical selection.

Use four greedy rounds. At each round rank edits by residual projection
after removing effects already available from current coefficients.
Profile six candidate edits with a common limit of 24 parameter trials
per edit, solving the joint linear output coefficients at each trial.
Retain the training-estimation winner to continue the path. Preserve
every intermediate candidate for selection on the internal training
reserve. Choose a simpler candidate within the larger of 0.0001 and 5%
of the minimum internal NMSE, then refit its linear gains on all available
training records. Keep a constant control. No extra numerical attempts for
the LLM. Charge cached work to every policy using it. Report actual
parameter evaluations, screen work and provider costs separately. Equal
fitting limits do not imply identical wall-clock or inference expense.

Check graph reachability, finite real expressions and fits. Handle unsupported
proposals by ordinary search. If an issued model cannot run on a future
command, record the failure and use the predeclared training mean as a
visible fallback. A test outcome cannot cause a substitute. Preserve
per-target, per-seed predictions and all failed proposals. Save training
choices across both cohorts, then issue predictions from command-only
requests before releasing any held-out measurement for scoring. Bind the
files to independent digests and require exact deterministic resume.
Allow implementation and numerical fixes using artificial fixtures before
opening outcomes. Document deviations. Never change the primary study
using its scores.

## Endpoints and stopping

Divide mean squared forecast error by the variance over available training
targets. Score every reserved point, average within record, then equally
over records, seeds, outputs and finally systems. Report means, medians
and paired outcomes for L vs D, LF vs L, LF vs D. Practical ties have
absolute difference at most max(0.0001, 5% of the smaller NMSE).
Show individual measured devices. On synthetic draws use paired resampling
of whole systems within strata for descriptive uncertainty. Do not treat
two seeds, repeated events or simultaneous outputs as independent studies.

Count valid proposals, distinct mathematical changes, activated paths,
retained new forms and the incidence of differing predictions among
plausible explanations. A distinct formula string does not establish
new mathematics. Check functional equivalence numerically up to shift
and scale against the fixed vocabulary and label the limits of the check.
Report at least one alternative and the evidence that can or cannot
distinguish it when available. None of these scores establishes the true
physical meaning of an unmeasured coordinate.

Complete this comparison once. Do not reopen the primary freeze. Favor
the hybrid for further use if it preserves practical accuracy and adds
useful, independently checkable scientific hypotheses. Claim a predictive
advantage only for evidence on the relevant cohort. Retain a negative
finding. This is a bounded development decision, not a guarantee of
noninferiority on other systems.
