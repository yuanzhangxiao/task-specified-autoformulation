# Revising nonnegative relaxation equations from training evidence

The earlier T2 experiment tried a hand-specified fixed resting level for insulin, followed by a hand-specified reduction when predicted glucose was low. The portable rule enumerates these operators for each compatible target and admissible source. Its library also includes a transient initialized from a measured departure from rest. The library is an explicit design choice. The target, evidence triggering a revision, source, direction, and fitted coefficients can all vary between models.

## Input, decision and output

The parent equation is a declared nonnegative first-order relaxation with a positive time constant, a nonnegative initial value, and a causal production law. Write it as

\[
\tau_y\dot y = p(t)-y.
\]

The screen receives each parent forecast, the training observations, the graph's allowed sources, and reference events identified from the public input schedule. Measurements from later in a trajectory are available for comparing a forecast to data. A forecast itself uses only information the public task permits at that time.

| Training evidence | Candidate operator |
| --- | --- |
| With no explicit positive floor, the target settles to a reproducible positive level on reference events while its forecast settles too low | Estimate the resting level \(B\) on training tails. Try \(p(t)=\max(B,h(t))\), where \(h\) is the existing production law. |
| The parent has a fixed floor and observed \(y(t)<\min(y_{\rm parent}(0),B)-\epsilon_y\) | For each eligible current source \(x\), try a floor \(b(x)=B\exp[-k[\sigma(x-r_x)/s_x]_+]\), with \(\sigma\in\{-1,1\}\), \(k\ge0\), and \(p(t)=\max(b(x),h(t))\). This observed discrepancy violates a lower bound on the parent's forecast. |
| Before an external intervention, the target rises and later dips below its starting and resting levels, and the parent misses the initial rise | Try \(p_{\mathrm{new}}=p_{\mathrm{parent}}+q\), \(\dot q=-q/\tau_q\), \(q(0)=a s_y[\sigma(x(0)-r_x)/s_x]_+\). Enumerate allowed, varying initial sources and both directions. The measured sequence motivates an edit and leaves its mechanism open. |

Here \([v]_+=\max(0,v)\), \(r_x\) is the fitted reference for the source, and \(s_x,s_y\) are training scales. The decaying state has positive \(\tau_q\) and nonnegative \(a\); every trajectory uses the same coefficients. The floor returns to \(B\) at \(x=r_x\). Zero pulse strength recovers the previous model.

The screen first checks equation type, domain, and forecast availability. Controls must have consistent stable tails for the target and the nominated source. By default it uses the final 20% of each reference event and a stability band of 10% of the pooled training standard deviation. It uses a public target-unit tolerance when supplied and otherwise 5% of the target scale. These are explicit screening tolerances. A candidate can pass this screen and still fit poorly. A linked mass balance or a state with insufficient observations can legitimately receive no nominations.

## Retrospective check of the historical equations

On the 16 T2 training events, the same algorithm found five reference events with an underestimated resting level in the earlier recovery model. It nominated a fixed floor. For the fixed-floor parent, nine events violated its lower bound. The algorithm nominated ten source/direction choices for a variable floor, including the prior choice of low plasma glucose. For the parent already using that choice, one untreated event, `train_011`, had a missing initial rise. The algorithm nominated six pulse forms, based on initial plasma glucose, tissue glucose, and endogenous glucose production in either direction. This replay checks which edits the library can generate. Historical parameter fits and identification of the library itself used these studies.

## Forecast comparison on T2

The child adds a candidate pulse to a previously fitted parent and simulates downstream insulin action and disposal. Four rotations use eight events for nomination and parent fitting, four for selection, and four others for assessment. The parent coefficients, admissible pulse grid and forecast budget are shared across the two selection rules. One minimizes overall NMSE. The other ranks by captured rise-then-dip sequences and errors at the observed peak and trough, subject to limits on deterioration in whole-trajectory NMSE, meal peak size, fasting error, and false sequences. An exact tie favors the parent.

Only `train_011` showed the missed rise before treatment. A fold that had it for nomination lacked a confirming selection event, and a fold with it in assessment lacked a nomination witness. Both rules kept the parent in all four rotations. Each captured seven of nine observed sequences with one false positive, with mean three-target NMSE **0.028589**. The event-level capture means the extrema occurred in order, regardless of timing error.

With all 16 training events available for selection, 72 pulse settings competed with the parent. Selection on the ordered sequence picked low initial plasma glucose with normalized gain 4 and a 3-minute decay. The following values are for **the training event used to choose this equation**.

| Insulin quantity on train_011 | Measured | Full-training parent | Selected pulse |
| --- | ---: | ---: | ---: |
| Value at minute 8 (pmol/L) | 48.43 | 21.42 | 51.49 |
| Value at minute 41 (pmol/L) | 22.57 | 23.39 | 23.55 |
| Time of highest initial peak (min) | 8 | 0 | 4 |
| Height of that peak (pmol/L) | 48.43 | 25.59 | 61.29 |
| Time of minimum after that peak (min) | 41 | 10 | 39 |

The revised fit reproduces a rise followed by a dip but overshoots the peak and reaches it early. The fitted-parent forecast in the fold genuinely holding out this event remains 20.61 and 23.46 pmol/L at minutes 8 and 41. On four previously used validation schedules, both full-training models achieve NMSE **0.015667** and capture the one post-meal sequence. Those schedules scarcely activate the low-initial-glucose term. The test split stays closed.

In a separate training-only check, the shared nonnegative gain minimizing squared insulin error can be solved analytically at each of 65 decay times. The resulting best sampled low-glucose form peaks at 45.32 pmol/L at minute 6 and dips at minute 56. Two features limit the interpretation.

* Low initial plasma glucose, high initial tissue glucose and high initial endogenous glucose production each activate substantially on the same one of 16 training events. Their fitted-event activation vectors have cosine similarity above 0.9999998. These trajectories cannot reliably distinguish the sources.
* Holding upstream production and clearance fixed gives \(\tau_I\delta\dot I=q-\delta I\), \(q\ge0\), \(\delta I(0)=0\). Hence \(\delta I(t)\ge0\) for every pulse strength and duration. The parent already overpredicts insulin by 0.82 pmol/L at minute 41. This type of transient can correct the early rise but has no way to lower that later prediction. The argument requires the feed-forward structure of this particular frozen parent.

## Transfer beyond insulin

An archived reactor model contained \(\tau\dot T_j=T_{jf}-T_j\) with positive \(\tau\). Jacket temperature was hidden in the original hard task but measured in the easy task. After starting each forecast at its measured initial jacket temperature, the same screen nominated a fixed reference from two constant-input training controls. Five lower-bound violations then triggered candidate source-dependent floors. The training selection chose the direction activated by a colder inlet. Allowing all three families to profile the same grid of time constants gave jacket-temperature NMSE **1.016** for the original form, **1.026** for the fixed floor, and **0.257** for the selected modulated floor on four held-out jacket trajectories. The archived hard-task parent had already seen the same forcing schedules and reactor temperature, without the jacket measurements. This is a component forecast, with no claim about full-reactor accuracy or fresh operating conditions.

The same check abstained on the coupled basin's downstream mass balance. The family is available wherever the equation, public constraints and data support it. Forecast adapters for richer equations must respect shared consumers and existing balances.

## Running the experiment

The CPU commands below consume the existing pinned packets and parent-model receipts in the project checkout. Selection reads training events, including the internal event splits. The report runs a separate descriptive replay of the frozen choices on the four earlier validation events.

```bash
.venv/bin/python -m scripts.run_t2_sequence_revision
.venv/bin/python -m scripts.replay_equilibrium_nominations
.venv/bin/python -m scripts.profile_t2_sequence_excitation
.venv/bin/python -m scripts.audit_equilibrium_family_portability
.venv/bin/python -m scripts.report_t2_sequence_revision
```

The HTML, comparison plot, training selections and deployable model are in `output/t2-sequence-revision-20261130/`. The reactor and basin audit is in `output/equilibrium-family-portability-20261130/portability.json`.

For a new graph, run the public entry point on a JSON packet with `graph`, `events`, and optional per-target `tolerances`. For a relaxation, declare `kind`, `nonnegative`, `active` (zero, fixed, modulated or other), and its admissible `sources`. A fixed law can supply its actual `fixed_level`. Set `pulse_sources` to the subset the initialization contract makes available at time zero. Each training event supplies its ID (`trajectory_id`), `time`, `observed` and `predicted` series, a Boolean `rest` for its reference regime, and optionally `quiet_until` for a pre-intervention segment. The output lists witnesses and nominations for each target.

```bash
.venv/bin/python -m scripts.nominate_equilibrium_revisions packet.json nominations.json
```

For a standard archived model, supply `candidate` instead of `graph`, plus `metadata` containing `nonnegative_channels`, `available_sources`, and optionally `initialization_sources` and `protected_states`. The reader recognizes direct positive-time-constant lags of the form `(u-y)/tau` and their explicit numeric-floor variant. Other relaxations can enter through the typed graph. A protected balance is skipped. When the packet also supplies the ordinary benchmark validation `context`, the CLI writes the complete child models that compile, including any new state, initialization, and shared parameters. Each rejected edit carries the compiler's reason. The fitting engine still has to estimate the parameters. Supplying an available source for ongoing dynamics alone does not authorize its use in a new latent initializer.
