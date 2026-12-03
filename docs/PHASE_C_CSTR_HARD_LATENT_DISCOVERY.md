# CSTR-hard from scratch

The public task asks for separate feed, reaction and jacket contributions to the
temperature balance. Temperature is the sole target. Feed concentration, feed
temperature and jacket-feed temperature are the available schedules. The public
release supplies a common hidden preparation and an initial temperature reading.

## Algorithmic search

The scalar constructor from CSTR-easy runs unchanged against the hard packet. It
searches instantaneous terms and optional coordinate shifts involving supplied
signals. It cannot generate an independently evolving hidden state.

A separate constructor tests whether an input leaves a delayed contribution
to the target rate. For every list of zero, one or two eligible inputs, with
repetition allowed and order ignored, it writes one equation per entry:

```text
dy/dt = b - p(y - m) + sum_i a_i (u_i - v_i) + sum_j z_j
dz_j/dt = -p_j z_j + g_j (u_driver(j) - v_driver(j))
y(0) = measured initial output
z_j(0) = one fitted constant shared across training and validation events
```

The centers m and v are means of initial readings from the fitting portion.
The output memory and hidden relaxation rates are positive. The gains and hidden
initials are signed. For fixed rates, gains and initials enter linearly, so
they are fitted jointly by least squares. Three deterministic starts search the
rates with at most 36 optimizer evaluations each. The piecewise-linear inputs
admit exact model forecasts over each sampling interval. The algorithm receives
no initial topology, prior fitted parameters or hidden trajectories.

There are ten candidate graphs with three public inputs. Eight training events
fit their parameters. Four disjoint discovery events rank the graphs by count
of complete shape passes, then by mean NMSE, with fewer states breaking ties.
The selected graph is refitted on the twelve events before scoring four reserved
training confirmation events. A final fit uses all sixteen training events.
The selected graph, coefficients and initial values are sealed before the four
public development validation forecasts. NMSE averages per-event squared error
normalized by the pooled fitting temperature variance. The final test stays closed.

The post-selection zero-state comparison fixes the empty driver list and uses
the same fit budget, events, and direct-input terms. Its forecast isolates the
incremental benefit of delayed states. DOP853 independently replays the frozen
latent equations at each input knot. The latent states represent signed delayed
contributions to the temperature rate. Establishing a physical reaction or jacket
state requires evidence beyond forecast accuracy.

Run from the project root:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m scripts.run_public_latent_discovery --training-only
.venv/bin/python -m scripts.run_public_latent_discovery
.venv/bin/python -m scripts.audit_public_latent_fit
.venv/bin/python -m scripts.report_public_latent_discovery
```

[Development report, selected equations and trajectories](../output/cstr-hard-latent-discovery-v1/REPORT.html)

## What the easy search actually contained

In the earlier protected-revision experiment the library explicitly supplied the
stock-balance family. For an eligible stock X and feed F it wrote
`Z(0)=T(0)+k X(0)`, `T=Z-k X` and
`dZ/dt=a(Tf-T)+b(Tj-T)+c(F-X)`.
The algorithm selected the pairing and gains. The later from-scratch scalar
search exposed separate level, same-unit difference, and optional signal-change
columns. It selected the concentration difference and change alongside two
temperature differences. Grouping those two concentration terms after fitting
recovers the same balance. Both constructions roll out a derivative-free ODE.
The levels-only arm has no signal-change column.

## Independent GPT-OSS-20B proposals

The same neutral proposal request used on easy was issued with the hard public
specification and sampled observations from the eight fitting events. The five
seeds each propose a complete model. The numerical worker uses a restricted
expression grammar to fit explicit equations. Executable transcriptions are
audited against the raw responses and bound to their hashes. This interface
still requires a human or agent to resolve notation and to exclude scientifically
ambiguous expressions.

```bash
.venv/bin/python -m scripts.cstr_public_proposals prepare --difficulty hard
.venv/bin/python -m scripts.cstr_public_proposals submit --difficulty hard
.venv/bin/python -m scripts.cstr_public_proposals fetch --difficulty hard
# With the audited transcriptions in the campaign directory
.venv/bin/python -m scripts.fit_hard_public_proposals --training-only
.venv/bin/python -m scripts.fit_hard_public_proposals
.venv/bin/python -m scripts.report_hard_public_proposals
```

The training-selected proposal, seed 100, directly used the three public inputs
and one observed state. Its mean development NMSE was 0.07213, with zero of four
events passing all shape checks. The seed-102 Arrhenius alternative had 0.007945
and passed three events. It remained an alternative because another candidate
ranked first on training. Only seed 103 declared a hidden reactor concentration.
Its two displayed RHS records disagree about using current or time-zero values.
Both interpretations were fitted and scored as diagnostics outside selection.
No seed generated a jacket-temperature state.

The algorithm selected hidden contributions driven by feed concentration and
jacket-feed temperature. All four training confirmation events and three of four
development events passed. The observed minimum on val_001 occurred at 12.7;
the model put it at 14.9 against the 1.5-unit tolerance. Development mean NMSE
was 0.001904, compared with 0.002525 for the same fitter without hidden states
and 0.01163 for the unchanged scalar search. These development comparisons do
not establish a unique hidden reactor mechanism.

```bash
.venv/bin/python -m scripts.report_public_latent_discovery --proposals output/cstr-hard-20b-forecast-fits-v1
```

[All 20B equations and trajectories](../output/cstr-hard-20b-forecast-fits-v1/REPORT.html)
· [Reply-bound transcriptions](../output/cstr-hard-public-proposals-20b-v1/transcriptions.json)
