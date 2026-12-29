# Benchmark expansion: development generator

29 December 2026, revision 2.5 · Development only. No frozen data, prompt, split,
catalog or evaluation result changes. Nothing here is a release.

`src/autoformalism/benchmarks/expansion/` generates nine driven, partially
observed systems with a canonical and a changed law each. It qualifies all 136
conditions of the frozen run grid and writes one complete example. Large runs and
any release wait for review of the exported files, the observation permissions and
the cost.

Revision 2.2 changed how submissions are checked and scored. Revision 2.3 checks the
custodian's files as strictly, scores both kinds of result with one command, separates
what a replay shows from what a model's equations contain, and registers the grouped
halves. Revision 2.4 gives credit for behaviour to valid curves only, separates what a
sentence states from stronger readings of it, refuses windows that leave their run, binds
the purpose, the list of methods and the code to a study, and declares the largest
possible value of every fraction. Revision 2.5 draws the final test from a public random
number that is announced together with all finished models, so nobody has to keep a secret,
and lets everybody repeat it with one command on any Mac or Linux computer. It also counts a
fallback as a failed event and averages the repetitions of a method.
**The systems and all 136 training packets are those of revision 2.1**, bit for bit; tests
pin the identities of the nine primary packets.

## What the suite can support

These are nine low-dimensional driven ODEs under restricted observation, in eight
field labels. Count each design once in the primary mean and summarize law,
naming, noise and sampling changes within a design. Also report the mean over
equation families: A1 and A5 share an input-fed pool with autocatalytic transfer,
and A2 and A4 share a rational consumption term. A8's recovered fraction does not
feed back into the measured output, so four written states are not four
recoverable coordinates. Broad transfer to arbitrary systems is not tested.

| Key | Field | Input | Measured (hard) | Hidden | Source and changes |
|---|---|---|---|---|---|
| A1 | biochemistry | F6P supply | ADP | F6P | ODEBench 39. Its second equation has a wrong state index, c₀x₀ for c₀x₁; the Sel'kov form is used. Constant 2.4 → 0.15, supply 0.07 → 0.7, 2 time units per template unit |
| A2 | chemistry | feed rate | iodide | chlorite | ODEBench 42, which labels the second state ClO₂. In the Lengyel–Epstein model it is chlorite, ClO₂⁻. Feed 8.9 → 5 |
| A3 | physics / electronics | bias current | voltage | phase | ODEBench 43 in junction variables. Drive 1.67 → 0.3. Currents use one reference scale I₀ in both laws |
| A4 | microbiology | nutrient supply | nutrient | oxygen | ODEBench 48. Supply 18.3 → 30, 2 time units per template unit |
| A5 | chemistry | supply of Y | X | Y | ODEBench 50 (Schnakenberg), constants unchanged |
| A6 | optics | pump rate | photon number | inversion | Two-state laser of Milonni and Eberly (Strogatz, Exercise 3.3.1), synthetic G = 1, k = 1, f = 0.2. ODEBench 12 is a different one-state model |
| A7 | neuroscience | left and right stimuli | both percepts | both adaptation states | ODEBench 62. Adaptation influence 0.4 → 3, rate 1.0 → 0.1 |
| A8 | epidemiology | contact level | infectious fraction | susceptible, exposed, recovered | ODEBench 63. Transmission 0.28 → 0.45 times the contact level, fixed seed, days |
| chemotaxis | systems biology | attractant (µM) | kinase activity | methylation level | Tu, Shimizu and Berg (2008) with Shimizu, Tu and Berg (2010) kinetics |

Each system's `provenance` quotes the source verbatim, lists corrections and
changes, and gives the adapted form in the same notation. One test evaluates that
form against the implemented law. The qualification command compares the quotes
with the pinned ODEBench file (commit `32dd990839ae`, MIT licence).

## Conventions

- **Inputs.** Every input is the piecewise-linear interpolant through its 601
  published knots. The reference solver (DOP853, relative and absolute tolerances
  1e-11 and 1e-13) restarts on every knot interval.
- **Events are integrated one at a time.** Training data are therefore bit-identical
  whether or not a held-out schedule exists. `events.py` holds only the 16 training
  events; `holdout.py` holds the rest.
- **Matched controls.** Every event names a control and one comparison type:
  `single_input`, `joint_inputs` or `start`. The type is checked against knots and
  starts. For joint events the record states how long one input varies alone. In A7
  each eye's pulse forms a complete 2 × 2 design with a step of the other eye, with
  the same direction and timing on both backgrounds.
- **One question per system.** The formal requirement and the constraints on the
  common output are the same in every tier and rendering. Constraints are stated in
  every prompt. `anonymous` removes names and units. `renamed` removes names only
  and is off the grid. The easy tier adds the hidden quantity as a target. A8 also
  has a `swap` tier that measures the susceptible instead of the exposed fraction.
- **Graph readings.** A2, A3 and A4 use the delayed path that their text states, not
  the feedback route, which also assumed nonlinearity and persistence. A graph cannot
  certify a sign, a missing bypass, the identity of a hidden state or an actual return
  to baseline; `clauses.py` lists these per clause (see below). Only A7 needs an extra
  search assumption.

## What a learner receives

A learner packet is one folder with exactly four files: `proposer_prompt.txt`,
`task.json`, `observation.json` and `train.json`. Event names are opaque and shared
by all presentations of a system. The folder is named by the digest of its own
content, so nothing in it identifies the system, the law, the tier or a sibling noise
draw. Copy one folder per run into the learner's environment.

Noise is drawn with the shared generator on the full grid, then targets are thinned,
and public names come last. Sparse packets use their own schema (`observe.py`): the
clock and every input knot stay complete, a mask marks the readings, and no
placeholder stands in for a missing one. The frozen reader refuses them; a method
needs a mask-aware adapter. Dropping input knots together with the targets would
change the outputs by up to 0.47 SD at stride 2 and 1.28 SD at stride 4.

The custodian keeps the design manifest, the law, hidden states, validation and test
targets and the scoring key. Future requests hold starts, clocks and commanded inputs
only, in the shared evaluation format.

## Checking a submission

`submission.py` judges every requested event before anything is scored. It needs only
the request and the task, so a method can run the same check on its own file first.

```json
{"format": "expansion-forecast-1", "packet": "packet_…", "method": "…",
 "events": {"<slot>": {"time": [0.0, …], "targets": {"ADP": [0.7, …]}},
            "<slot>": {"failed": "why there is no forecast"}}}
```

- An event is valid if it holds exactly the declared channels, one number per clock
  time, the clock of the request, the declared start, and values that respect the
  declared constraint at every sampled time. Types are read before any conversion, so
  a Boolean between numbers is refused.
- `method` is the registered name of the method. The scorer refuses a file that names
  another one. A file without a name can be scored, but the custodian is told that nobody
  would see if two such files were exchanged.
- Nothing is repaired or clipped. The start may differ by floating-point rounding
  (1e-9 relative); the constraint is literal.
- A missing, failed or invalid event stays on the roster as a failure. An event that
  was never requested refuses the whole submission.
- `"fallback": true` marks a forecast that did not come from the method's own model, for
  example a start that is held because the model diverged. **Such an event has failed**,
  however good its curve is. Its number stays as a raw error, and it is counted apart.
- **Only a valid curve can show a behaviour.** An invalid event may hold complete numbers
  for a raw error. `Submission.curve` returns nothing for such an event. The behaviour of
  a replay is read through it, and the withheld consequences fail before they are read.

### Largest possible values

The prompts and the frozen task schema state that an output is always positive, never
negative or of either sign. They cannot say that a fraction ends at one. `ranges.py`
declares these upper bounds for every tier and name: one for the fractions of A8 and for
the kinase activity, four for the methylation level (four sites per receptor). Zero is
excluded where the text says positive and allowed where it says never negative. An upper
bound is allowed itself.

- **A forecast beyond a bound stays valid**, because the learner was not told. In
  anonymous packets not even the unit is shown. Such events are counted beside the valid
  ones (`valid_beyond_range`) and change no error.
- The bound belongs to the clean quantity. The truth has to respect it, or the study is
  refused. **A noisy reading is never judged by it.** With the development noise seed, 24
  of the 81 noisy packets hold readings outside the range of their own quantity: 10,387
  lie below the stated constraint and 173 above one, of 865,440. Nothing is clipped.
- "Qualified" in this document means: complies with the *stated* constraints.
- To make the bound a rule, a later version has to say it in the prompt and in the task
  schema. That changes the identity of the packets.

## Checking the answer key

Every error is measured against the key, so a faulty key still gives a plausible score.
`answer_key.py` therefore judges the custodian's files before any method's.

- The truth has to pass the check that a forecast passes: channels, number of samples,
  number types, starts and value constraints. Its starts agree with the request exactly.
  The clean training curves that set the error scale have to pass it too.
- There is one answer per requested slot, one private name and one declared role per
  event. The packet agrees with the request and the phase with the design file. A request
  holds schedules and nothing else, and every slot is the digest of its own schedule.
- The error scales come from the clean version of exactly the fitting events that the
  learner received. Clean readings have to be equal. For noisy readings the declared
  noise SD has to be the declared percentage of the clean SD; without that, the other law
  of the same system would pass.
- **The answers fit the packet and each other.** The systems are deterministic and share
  one hidden preparation. Two clean runs with equal starts and equal inputs up to a knot
  therefore have equal outputs up to it. Answers of another law, exchanged curves, a
  second truth for one schedule and a request on another clock are found this way.
- Every claim names a known measurement, rule, unit and options. A misspelled word would
  otherwise be ignored and change an outcome. No claim or component occurs twice.
- **Every window fits its run.** It lies inside the clock, starts after the input has
  changed and holds enough knots for its statistic. A reading at the end of a held input
  needs every input to stay at one level from the change to the end. A reading after a
  pulse needs an input that has returned, and at least three samples after that. A search
  over the rest of a run says so itself. This is checked before any reference is read,
  also when schedules are locked. Python shortens a slice that leaves its array, and the
  shortened window looked informative.
- A name that occurs twice in one JSON object makes a file ambiguous. It is refused, as it
  is for a method.
- `design.json` binds all of it: packets, outputs, roles, clean packets, largest values
  and the digests of requests, answers, claims and protocol. Its own digest covers the
  whole study and is published before any forecast.
- **A digest shows that a file has not changed. It does not show that the file was
  right.** Every study of the builder is therefore also compared with the code: systems,
  families, shared outputs, largest values, roles, time scales and claims have to be the
  registered ones, and a control has to keep every input still. The builder itself
  compares each written event with its schedule. Only an invented example may define its
  own systems. These checks find mistakes. Whoever wants to cheat could still write other
  files. The command `repeat` finds that for a final test, because it computes everything
  again.
- **`protocol.json` holds the purpose of the study, the complete list of methods and the
  code.** A method that hands in nothing stays in every table with all events missing. A
  folder of a method that was not registered stops the scoring. The code is recorded as
  Git's digests of everything at the top of the project except `docs`, the digest of every
  file that decides a schedule, a packet, a truth or a score, the versions of Python and the
  numerical packages, the library that multiplies matrices, and the last digits of four
  fixed solutions. The same record is published with the locked schedules and compared when
  a study is built and when it is scored. The commit itself stands in the announcement only.
  A later commit that only adds a document, such as a published digest, therefore changes no
  file of a study. Every module that Python has loaded has to be the file of this checkout
  that belongs to its name, and an ignored file that could be a module counts as a change.

A fault stops the scoring with a diagnostic and leaves no partial result. It is never
booked as a method's failure.

**Only the score of a final test can be formal.** It needs an announcement, the published
digests of the design and of the hand-ins, a statement where and when they were published,
hand-ins that were sealed before the first score, and a clean checkout with the code that
built the study. The program compares digests. It cannot check a date, and the result says
so. The same command scores a development comparison or a rehearsal, and the result keeps
that name. The schedules of a rehearsal are marked and cannot serve a final test.
`result.json` holds the purpose, the round of the draw, the missing conditions, a correction
of the code after the announcement, the hand-ins that could not be used and the digests of
all tables.

**Repetitions.** `pysr.s0.common` and `pysr.s1.common` are two repetitions of
`pysr.common`. They are numbered from 0 without a gap, every budget has the same number of
them, and names that differ in upper case only are refused. Otherwise a repetition could be
missing or stand alone without anybody noticing. `scores.csv` lists each of them.
`repetitions.csv` gives every method its mean and its median over them. `paired.csv` compares
two methods event by event after averaging their repetitions, and system by system with
their medians and a sign test. `consequences_over_repetitions.csv` counts the consequences of
all repetitions of a method together.

**What decides.** `decision.py` holds the rule by which the pipeline may be called better than
an external baseline, and the scorer applies it: `decision.csv` joins both budgets, and
`decision_by_system.csv` shows the errors behind every count. The announcement contains the
rule with all names. It is refused if one of the methods is missing or if the code has another
rule. The section "What decides" of the
[plan](PHASE_C_EXPANSION_VALIDATION_PLAN.md) gives the reasons.

**Other computers give other last digits.** numpy alone has two official versions for a Mac.
The largest difference of a true answer between those two, or between a Mac and Linux, was
2.5e-13 training SD, but thousands of last digits differ and so does every digest. `repeat`
therefore compares numbers, which have to agree to nine digits, and reads the nine training
packets from the published study. On the same kind of computer all digests are the same.
Numbers that are nothing but rounding may differ altogether: the drift of a forecast that has
settled is 3e-17 with one matrix library and 4e-17 with another. So differences below 1e-12 are
none, and two methods whose errors agree to six digits tie. Otherwise the last digits would
name the winner, and each computer another one.

**`repeat` makes every published file again and compares it as a whole.** Its first version
skipped fields that depend on last digits, and believed what the result said of itself. That
left holes: two events could exchange their true answers, because the names of events were
skipped. Now whatever can differ is checked in another way, and the events are drawn by the
code of the announced commit in a copy of its own, not by the present code.

## Forecast error and coverage

The error covers the six test events of a system. Challenges and the undisturbed controls
belong to the withheld consequences. **Coverage is therefore reported for all requests
and apart for forecast events, challenges and mandatory controls**: a submission can have
a complete error and still lack a control. Each of the three also has an error of its own.
Only that of the forecast events is a score.

`accuracy.py` divides the mean squared error after time zero by the population variance
of that output over the clean fitting events with their starts. Outputs, events and
systems then get equal weight, one level at a time; a second mean weights equation
families equally. Noise, thinning, names and extra sensors never change the scale, and
extra sensors are reported apart.

- **An incomplete mean is withheld**, and the counts say why. A median, a lowest and a
  highest value count what is missing as infinite. A complete curve that breaks its start or
  constraint keeps a separate raw error, never a score. An error beyond the floating-point
  range is infinite and never drops out.
- **Valid curves that never move are counted** (`valid_but_constant`). For a method that
  should move, this can be a held start that nobody marked as a fallback.
- **Events whose start lies outside the fitting range are reported apart**, next to the
  pooled mean. A command outside the fitting range is a second, independent flag.
- `paired` compares two methods on the events that both forecast validly, with equal
  weight per event and per system, and lists the events that contribute most. A few
  extrapolations can carry most of a mean.
- A study holds one packet per system. Other conditions, such as a noise level, are
  studies of their own.

## What a clause states

A directed route in a model is not the behaviour that the sentence describes, and the
behaviour is not the mechanism either. For every condition that one of the ten sentences
states, `clauses.py` keeps three findings apart. There is no combined verdict.

| Finding | What it is | What it cannot say |
|---|---|---|
| Equations | What to look for in a fitted model, for example the sign of a route or a missing bypass. The check is made elsewhere: present, absent, unclear or not checked | Whether the fitted prediction is right |
| Behaviour | 25 contrasts between two or three training runs, each with direction, size and time. A replay agrees, differs in size or time, fails, is indeterminate, is cut off or is unavailable | Whether the mechanism is in the equations. A failed check refutes the fitted prediction only. A missing or invalid replay is no evidence, and neither is a curve that a method replaced by a fallback |
| Unresolved | What neither can settle, such as the identity of a hidden quantity | |

**A stated condition is an obligation, a stronger reading is not.** Conditions are worded
as weakly as the sentence allows. What a careful reader might add is listed apart. For
A2 the text states that an internal level responds to iodide and removes it. That iodide
*raises* this level, a negative feedback, is a stronger reading. For A3 the text states
that something accumulates and opposes the current. A pure integral without a leak and a
feedback from the measured voltage are stronger readings. A model without them has not
broken the sentence.

**A contrast stands beside a stated condition only if every usual form of that condition
can show the effect.** Otherwise a model could do all that the sentence says and still
fail. A4 is the example. A consumption k·N·O or a saturating one in N does everything
that its sentence states, but more nutrient then means less oxygen and so less
consumption: a positive loop, and two runs with different starts never change their
order. In the true system they do, because its consumption falls at high nutrient. This
contrast is therefore kept beside the sentence and not under it. For the same reason the
overshoot in chemotaxis is a stronger reading: a compensation that only weakens the effect
of attractant returns and never overshoots. Of the 25 contrasts, 12 belong to eight stated
conditions, 8 to stronger readings and 5 to facts that the text does not mention. Counts
are given once per contrast and separately for the stated conditions and the stronger
readings, because contrasts share runs.

**An effect counts from half of the true one.** The limit of 0.05 SD says which true
effects are large enough to be asked about. A replay agrees from half to twice the true
size and differs outside. It fails if the effect is absent, reversed, or both below half
of the true one and below 0.05 SD.

- **Signs are given for each route on its own.** The sign of a link is that of its partial
  derivative over all training runs. If it changes there, the route has no single sign.
  Derivatives of one moment are not multiplied, because two links can act at different
  times. Products along routes with different numbers of links have different time units
  and are not added. For a net sign, change the source and read the model's own output
  after one stated lag, or integrate it over one stated time.
- **A missing bypass is an equation question.** Only A8 says "only". Every effective path
  from the transmission flow into the infectious balance has to pass through the proposed
  incubation quantity. Holding all hidden quantities at once is not enough, since that
  also blocks routes unrelated to incubation, and an unclear role leaves the question
  open. The early response cannot replace this check. The second reading over the first is
  7 for one slow stage and 3 for a direct linear term, but 6.1 with a small bypass beside
  the stage, 6.0 for a direct fourth-power term and 3.4 for one fast stage alone. Two slow
  stages in a row give 15. That is more gradual than the data, so such a model differs. It
  does not fail, because it has an incubation.
- **A growing effect is no proof of multiplication.** The first effect of extra contact
  doubles between day 20 and day 60 in A8. A linear time-invariant system would show no
  growth, so the response depends on the time of the change. An input that only adds to a
  rate can do the same: with x' = −0.07 x and y' = 0.1 (u − 1) − (0.1 + x)(y − 0.1) from
  x(0) = 20 and y(0) = 0.1, the first effect grows by 107% between the same two onsets,
  because the background slows the decay.
- **Early readings can be too small to judge.** Three contrasts read the first one or two
  samples after a change, where the true differences are 0.0006 to 0.004 SD. A forecast is
  asked to be accurate to 0.001 SD. Such a reading gets a label only if the label is the
  same for every curve within the numerical error, and is *indeterminate* otherwise.
  **Even the exact curves then leave the two early readings of A8 open.** A wrong curve
  must not do better, so nobody earns an agreement there: a response that is 20 times too
  large can have a clear ratio, and it may be the right one. Only a clear miss can be
  shown. An agreement needs curves that are accurate to 0.000067 SD for the gradual start
  and to 0.00035 SD for the growing effect. The true values themselves agree between three
  solvers to eight digits. These readings are for clean curves: with 1% noise a single
  sample scatters by 0.01 SD.
- **The two eyes and the two directions of A7 stay apart**, and each keeps its size.
- **Returning toward a level is not settling at it.** The chemotaxis sentence states the
  first. The second, within 0.05 SD, is a stronger reading. It needs 100 further samples
  inside the band. An entry near the end of the run is cut off, unless it already comes
  more than twice as late as the true one.
- **A return is read twice.** A contrast is a difference to the undisturbed run, and a
  predicted undisturbed run can drift. The difference then returns although the output
  itself does not. The six contrasts about an old level are therefore also read from the
  run's own level just before the change. In one saved fit of an earlier study the
  difference returns fully (1.07) while the output overshoots its own old level by 72%,
  because its undisturbed run drifts by 0.79 SD.

The most useful contrast compares two runs with equal inputs and different starts. In A1
to A6 their order reverses. A model cannot reproduce that if its output is itself the
state of an ODE with unique solutions, started at the measured value, if every hidden
quantity starts from the shared preparation and does not respond to the output, and if
nothing else remembers the start. Both runs then obey the same scalar equation with the
same forcing, and two of its solutions cannot cross. The order also stays in many models
whose hidden quantities do respond. Take the output and all hidden quantities that both
respond to it and act on it. If every effect among them keeps its sign and every feedback
loop among them is positive, the order stays (a monotone system). For any other model only
a simulation can tell. The converse fails: a negative loop can also keep the order.

Saved fits from two separate development studies agree with this argument. They made
24 selections for A1 to A6, 20 distinct models. All 13 selections without a link from
the output to a hidden state miss the reversal, and all 11 with one reproduce it.

## Internal halves

`folds.py` audits any split of the 16 training events and offers one prespecified
alternative to alternating halves. It was chosen from schedules and starts only. The
halves are not part of any packet.

**The grouped halves are registered** in `configs/phase_c_expansion_grouped_halves.json`
with the rules of a comparison on them. Every method fits the same events of a half and
selects inside that half, before any of its forecasts is scored. The undisturbed run is
fitted in both halves and never scored. Each half has its own error scale, from its own
fitting events. The 8 and 7 omitted events of a system are pooled with equal weight per
event. That gives 135 scored events; alternating halves score 144.

| System | Halves | Planned comparisons kept, of 15 | Named contrasts held completely | Returned pairs | Start levels fitted | Whole factorials | Scored events with a new start / a new command |
|---|---|---|---|---|---|---|---|
| A1, A3, A5, each | alternating | 0 and 7 | 1 and 1 of 2 | 3 and 6 | 3 and 1 | none planned | 0 and 2 / 0 and 0 |
| | grouped | 7 and 8 | 1 and 0 of 2 | 6 and 6 | 2 and 2 | none planned | 1 and 1 / 0 and 0 |
| A2, A4, each | alternating | 0 and 7 | 1 and 0 of 1 | 3 and 6 | 3 and 1 | none planned | 0 and 2 / 0 and 0 |
| | grouped | 7 and 8 | 0 and 0 of 1 | 6 and 6 | 2 and 2 | none planned | 1 and 1 / 0 and 0 |
| A6 | alternating | 0 and 7 | 1 and 1 of 3 | 3 and 6 | 3 and 1 | none planned | 0 and 2 / 0 and 0 |
| | grouped | 7 and 8 | 2 and 0 of 3 | 6 and 6 | 2 and 2 | none planned | 1 and 1 / 0 and 0 |
| A7 | alternating | 6 and 0 | 2 and 0 of 6 | 1 and 0 | 2 and 2 | 0 and 0 of 2 | 1 and 1 / 1 and 0 |
| | grouped | 7 and 8 | 3 and 3 of 6 | 2 and 2 | 2 and 2 | 1 and 1 of 2 | 1 and 1 / 2 and 1 |
| A8 | alternating | 0 and 7 | 0 and 0 of 4 | 3 and 10 | 1 and 1 | none planned | 0 and 0 / 2 and 3 |
| | grouped | 7 and 8 | 3 and 0 of 4 | 10 and 6 | 1 and 1 | none planned | 0 and 0 / 0 and 0 |
| chemotaxis | alternating | 7 and 0 | 0 and 0 of 4 | 1 and 3 | 1 and 1 | none planned | 0 and 0 / 0 and 1 |
| | grouped | 7 and 8 | 0 and 4 of 4 | 3 and 3 | 1 and 1 | none planned | 0 and 0 / 0 and 1 |

*Values are for the first and the second fitting half. A returned pair differs in one
input that agrees again at the end.* Each shifted start occurs once and is an extreme,
so whenever it is omitted it lies outside the fitting range.

Planned comparisons and named contrasts are different counts. A planned comparison is an
event with its matched control. A named contrast needs two or three particular runs. At
least one fitting half holds all runs of 18 of the 25 named contrasts under grouping and
of 12 under alternation. Two rules, fixed from the input design alone, say what a half
can still read. They are counted apart and never as the named contrast:

- **Start against rest.** The grouped halves separate the two shifted starts of A1 to A6.
  Each half compares its own shifted run with the undisturbed one, which has the same
  input. All 12 such reversals are visible, from 0.063 to 3.47 SD of the fitting half.
- **Same history.** An early reading ends at a known knot. A missing run may be replaced
  by a fitting event with the same starts and the same inputs up to that knot, because no
  causal model can tell the two apart until then. This recovers the A8 scaling contrast
  in the second half, with the same value of 100%. No such replacement exists for the
  response to a held input after the shared history ends.

## Withheld consequences and their controls

`consequences.py` holds the sentences; `scoring.py` holds one shared set of
measurements and rules.

- A claim is scored only if its event and its control are both valid in every channel.
  Otherwise all its components are failures, whatever the shape looks like. One lost
  control fails every claim that uses it and leaves the forecast error of the other
  events unchanged.
- Reference status (informative, weak, censored, absent, dependent), forecast status
  and outcome are separate fields.
- Size, timing, recovery, the contrast with the control, peak delay, rise after release
  and settling are scored separately. Sizes below 0.05 SD are negligible, and that test
  comes before the ratio test. A size within 10% of the reference always matches, so a
  reference just above the limit does not fail a nearly exact forecast.
- Values within 0.01 SD of an extreme are tied with it. Its time is the middle of the
  tied stretch, so rounding cannot move it along a plateau. An extreme reached at
  separate times has a size but no time.
- **Recovery is the last entry into the band of ±0.05 SD**, with at least 10 template
  units left to see it. It is anchored at the end of the quiet interval, not at an
  excursion, so a second excursion postpones it whether or not it is exactly as deep.
- A peak needs a visible rise; the first value of a falling output is none. A returned
  share must lie within 0.5 of the true share, so an output that overshoots by most of
  its response has not returned. What has returned or declined is the least that holds
  throughout the last readings; a mean would accept an output that swings to the end.
- Features are read from the run's own level before the input changed. The error of that
  level is reported beside them. It is part of the forecast error for test events only,
  so `coverage.csv` lists a separate error for challenges and controls.
- Own-level readings and the contrast with the control are different components, so a
  drifting predicted control cannot create or hide an effect. A3 is judged on the
  absolute voltage.

**A control without any model already passes most of these tests.** It scales, shifts
or extrapolates training curves. It matches 154 of 176 informative withheld features.
(Revision 2.1 counted 156: for one A4 event the control predicts a negative nutrient
level, and the check now refuses that curve.) Features alone are therefore no evidence
of discovery. The separate response component asks for at most half of the RMS error of
the better of two forecasts that need no model: that control, and an output that does
not respond at all. An improvement below 10% counts as none. The component is
informative only where that error exceeds 0.05 SD.

| System | Withheld responses that can separate a model from the control (canonical / changed) | Best linear model, held-out NMSE (canonical / changed) | Power of the observed-only check at 5% noise | Law change: events above 0.1 SD, peak / RMS |
|---|---|---|---|---|
| A1 | 5 of 5 / 3 of 5 | 0.32 / 0.050 | 1.00 / 1.00 | 15 / 12 of 16 |
| A2 | 3 of 5 / 2 of 5 | 0.23 / 0.059 | 1.00 / 1.00 | 13 / 10 |
| A3 | 1 of 5 / 1 of 5 | 0.0087 / 0.018 | 1.00 / 1.00 | 15 / 15 |
| A4 | 2 of 5 / 1 of 5 | 0.37 / 0.39 | 0.33 / 0.61 | 11 / 8 |
| A5 | 1 of 5 / 0 of 5 | 0.012 / 0.0014 | 0.75 / 0.03 | 12 / 3 |
| A6 | 1 of 5 / 0 of 5 | 0.011 / 0.0053 | 0.50 / 0.30 | 10 / 5 |
| A7 | **0 of 3** / 1 of 3 | 0.0013 / 0.0026 | 0.96 / 0.94 | 9 / 0 |
| A8 | 2 of 2 / 2 of 2 | 0.22 / 0.20 | 1.00 / 1.00 | 16 / 15 |
| chemotaxis | 1 of 1 / 1 of 1 | 18 / 25 | 1.00 / 1.00 | 10 / 9 |

The linear model is a time-invariant input–output model fitted to clean training
data; the number is its mean NMSE on the six development test events (the larger of
the two outputs for A7). A method has to do better before its accuracy says anything
about nonlinear structure. **A7 is effectively linear over its scheduled range.** Its
changed law is localized: nine events exceed 0.1 SD at some time and none in RMS.

**A stronger model that was trained without the mechanism clauses forecasts most training
events almost exactly.** An independent state-space model with hidden states, fitted on
one half of the training events, has an error of at most 0.00025 on the other half in six
of the nine systems. Its replay also agrees with 23 of the 25 behaviour checks, as many as
the exact curves would, and clearly misses the other two. The model can represent feedback
and memory, so this does not make mechanisms unnecessary. It shows that accuracy on such
events and agreement in behaviour do not identify one. The equations, the withheld
consequences and events beyond the fitted range have to separate the methods. See
`docs/PHASE_C_STATE_SPACE_BASELINE.md`.

The observed-only checks are conditional. A1–A6 exclude a model whose only state is
the output (order reversal). A8 excludes a time-invariant one (rise and fall). A7
excludes two percepts with fixed inhibitory cross-effects, and chemotaxis excludes
activity alone with a fixed-sign attractant effect. The last two are design findings
with illustrative power, for a future prespecified check. None identifies a
particular hidden state.

## Verification

| Check | Result |
|---|---|
| Run grid | 136 of 136 conditions pass: 37 clean replays within 2e-6 SD, 18 sparse replays on the full clock, 81 noise draws with realized/declared SD 0.978–1.016 |
| Frozen pre-fit intake, unmodified | all 118 full-clock packets accepted; the whole clean roster prepared end to end (26 documents, 592 events); 18 sparse packets refused |
| Separately written equations, refined RK4, all events | within 1.3e-8 SD |
| Separate draft implementation, A1–A6 canonical | within 4e-11 SD |
| DOP853 against LSODA | within 9e-8 SD |
| Development and 540 throwaway private panels | every event in its domain, no censored reference |
| Revision 2.2 against 2.1 | 136 of 136 packet identities unchanged. No reference changes its status, among 288 on the development schedules and 6,300 on 540 new throwaway panels. Extreme times of informative references move by at most 10%, because they are now the middle of the tied stretch |
| Revision 2.3 against 2.2 | 136 of 136 packet identities, all 288 reference statuses and all outcomes of the simple control unchanged, and all 6,300 reference statuses on 540 new throwaway panels. The references of returns and declines move by about 0.01%, because these now have to hold throughout the last readings |
| Revision 2.4 against 2.3 | 136 of 136 packet identities, all 288 reference statuses, all outcomes of the simple control and all split counts unchanged, and all 6,300 reference statuses on 540 new throwaway panels |
| Revision 2.5 against 2.4 | the files that make systems, packets, schedules, truths, claims and readings are the same, except that the text beside one reading no longer says `-0.0000`. Changed are the key of the final test, the rules for a fallback and for a tie, and the tables over repetitions |
| Beacon of the final test | two relays of different operators give the same round. The signature of one past round is valid under the chain's public key, checked with an independent library, and not valid for the next round. The same signature plus a point outside the group, which a pairing alone accepts, is refused |
| Time stamp of the announcement | our reader and the official client lead four stamps to the same blocks, one of them made on 28 December. Two explorers of the chain confirm them |
| A complete final test with a round of the past and invented hand-ins, repeated from its files | on the same Mac with later commits in between: all digests the same. With another official version of numpy, and on Linux with another Python: the same numbers, largest difference 8e-15 of a curve, tables identical |
| The same with all 157 planned names, 29 December | the hand-ins were honest but difficult: nearly the same models, settled forecasts, missing files and fallbacks. The same result on the Mac and on Linux. The comparison of the day before would have reported one false difference there |
| Verdicts of `decision.csv` | all 54 rows agree with a separate program that was written from the text of the plan and reads `scores.csv` only |
| Two attacks on revision 2.5 by separate agents | nine and seven groups of findings. Among the first were a signature check that accepted forged values, digests that changed with a later commit, and true answers that could be altered after the build. Among the second were exchanged true answers and a correction with other events that `repeat` did not see. All are repaired and have tests |
| 864 forecast records of a separate development pilot | validity, start flags and errors agree with an independently written checker (errors within 1e-15 relative) |
| Rehearsal of the custodian's workflow on a throwaway schedule, nine systems | the truth matches every informative component without error and a constant output none; a lost control fails exactly the components that use it and no forecast event; a method that hands in nothing stays in every table; a repeat leaves every file unchanged |

One fixed RK4 step per sample gives errors up to 2.2 SD on A4 even with the exact
law, and four steps still 0.13 SD. Methods that integrate that way need smaller steps
there, or numerical error will look like a wrong model.

## Reproduce

```bash
export PYTHONPATH="$PWD/src:$PWD" OMP_NUM_THREADS=1
python -m pytest -q tests/test_benchmark_expansion.py tests/test_expansion_scoring.py \
  tests/test_expansion_release.py tests/test_expansion_submission.py \
  tests/test_expansion_answer_key.py tests/test_expansion_accuracy.py \
  tests/test_expansion_study.py tests/test_expansion_clauses.py \
  tests/test_expansion_folds.py tests/test_expansion_provenance.py \
  tests/test_expansion_announcement.py tests/test_expansion_repeat.py \
  tests/test_expansion_stamp.py
python -m scripts.benchmark_expansion.invented_example --output "$EXAMPLE_FOLDER"
python -m scripts.benchmark_expansion.describe --output "$TABLES_FOLDER"
python -m scripts.benchmark_expansion.qualify --output "$NEW_FOLDER" \
  --template "$PACKET/QUALIFICATION.csv" --draft "$PACKET/checks/qualify_draft.py" \
  --odebench "$PINNED_STROGATZ_EQUATIONS_PY" --workers 10
```

The invented example holds two made-up systems and six registered methods. It shows the
file formats and both scores without any benchmark content. A method checks its own file
with public information only:

```bash
python -m scripts.benchmark_expansion.evaluate check --packet PACKET_FOLDER \
  --request REQUEST.json --submission SUBMISSION.json
```

**The final test needs no custodian.** All methods, with the digests of their finished
models, the code and one future round of a public random beacon are announced first. The
round then gives the key, from which everything follows: schedules, answers and the order
of the requests. Nobody can know or choose the test before the models are fixed, and
everybody can repeat every step. The study is built and checked as the scorer will check
it, and a handout with packets and requests is written. Folders inside a Git repository are
refused, and so is a handout that would hold the study or the key. After the last forecast
all hand-ins are sealed, and only then scored. Sealing first lists what has arrived. It
stops at a missing file, at one in the wrong place and at one that is refused as a whole,
until whoever runs it says that nothing more will come. All commands can be repeated after
an interruption, and files that exist have to be identical.

`docs/PHASE_C_FINAL_TEST.md` is the guide with all commands: `announce`, `stamp`,
`lock_schedules`, `custodian build`, `evaluate receive`, `evaluate score` and `repeat`.

`python -m scripts.benchmark_expansion.custodian rehearse --folder NEW_FOLDER` runs all
steps on a throwaway schedule with invented submissions, one of them without a control and
one that never hands in anything, and then once more. `custodian develop` builds the same
kind of study for the 36 public validation events, without withheld consequences.

## Decisions for the primary comparison

- A7 keeps its stimulus range as a two-input control that is effectively linear. A
  wider range would be a separately registered extension.
- Model selection uses training events only. Validation requests exist for historical
  methods that need them; those runs form a separate, labelled track with locked
  candidates and an equal, logged number of queries.
- The final test is drawn from a public random number, announced after all models are
  frozen. The project lead decided this on 28 December, in place of a custodian who
  develops no method.
- The next internal comparison uses the registered grouped halves. The alternating halves
  stay as the record of earlier studies.
- An independently written state-space baseline has qualified on the nine clean packets,
  with its latent size chosen on training events (`docs/PHASE_C_STATE_SPACE_BASELINE.md`).
  It was fitted before the common budget was agreed and is a historical reference there.
- A development comparison on the 36 public validation events follows once every method,
  model, rule, budget and failure policy is fixed
  (`docs/PHASE_C_EXPANSION_VALIDATION_PLAN.md`). It is reported apart from the grouped
  halves.

## Open items

- A mask-aware reader for the methods that run the 18 sparse conditions.
- Held-input assessment panels with declared measurement scales and power. The
  forecast files must not be relabelled as held-input data.
- An external review of the formal readings and of the clause records.
- The study builder covers the nine clean primary packets. Noisy and sparse conditions
  need a private noise seed and studies of their own.
- A second type of law change, the scalar verification tasks, an ecology system, a
  coupled mechanical system and an independently measured series.
- Provenance and redistribution review, and release packaging.
