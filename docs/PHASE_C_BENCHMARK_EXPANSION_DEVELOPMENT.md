# Benchmark expansion: development generator

25 December 2026, revision 2.1 · Development only. No frozen data, prompt, split,
catalog or evaluation result changes. Nothing here is a release.

`src/autoformalism/benchmarks/expansion/` generates nine driven, partially
observed systems with a canonical and a changed law each. It qualifies all 136
conditions of the frozen run grid and writes one complete example. Large runs and
any release wait for review of the exported files, the observation permissions and
the cost.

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
- **Graph readings.** A2, A3 and A4 now use the delayed path that their text states,
  not the feedback route, which also assumed nonlinearity and persistence.
  `clause_audit` lists what a graph cannot certify (a sign, a missing bypass, the
  identity of a hidden state, an actual return to baseline) and any extra search
  assumption. Only A7 has one.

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

## Withheld consequences and their controls

`consequences.py` holds the sentences; `scoring.py` holds one shared set of
measurements and rules.

- A forecast must be complete, finite and numeric on the exact clock of the event and
  its control. Anything else is a failure and stays in the denominator.
- Reference status (informative, weak, censored, absent, dependent), forecast status
  and outcome are separate fields.
- Size, timing, recovery (inside ±0.05 SD for 10 template units), the contrast with
  the control, peak delay, rise after release and settling are scored separately.
  Sizes below 0.05 SD are negligible, and that test comes before the ratio test.
- Own-level readings and the contrast with the control are different components, so a
  drifting predicted control cannot create or hide an effect. A3 is judged on the
  absolute voltage.

**A control without any model already passes most of these tests.** It scales, shifts
or extrapolates training curves. It matches 156 of 176 informative withheld features.
Features alone are therefore no evidence of discovery. The separate response component
asks for at most half of that control's RMS error, and it is informative only where
the control is more than 0.05 SD from the truth.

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

One fixed RK4 step per sample gives errors up to 2.2 SD on A4 even with the exact
law, and four steps still 0.13 SD. Methods that integrate that way need smaller steps
there, or numerical error will look like a wrong model.

## Reproduce

```bash
export PYTHONPATH="$PWD/src:$PWD" OMP_NUM_THREADS=1
python -m pytest -q tests/test_benchmark_expansion.py \
  tests/test_expansion_scoring.py tests/test_expansion_release.py
python -m scripts.benchmark_expansion.qualify --output "$NEW_FOLDER" \
  --template "$PACKET/QUALIFICATION.csv" --draft "$PACKET/checks/qualify_draft.py" \
  --odebench "$PINNED_STROGATZ_EQUATIONS_PY" --workers 10
```

Before a prospective comparison the custodian locks fresh schedules. The command
draws them from a random private key, refuses a folder inside a Git repository, and
publishes only digests:

```bash
python -m scripts.benchmark_expansion.lock_schedules \
  --private "$HOME/custodian/expansion-1" --commitment expansion-1-commitment.json
```

## Open items

- A mask-aware reader for the methods that run the 18 sparse conditions.
- Held-input assessment panels with declared measurement scales and power. The
  forecast files must not be relabelled as held-input data.
- An external review of the formal readings; the generated catalog is a draft.
- A second type of law change, the scalar verification tasks, an ecology system, a
  coupled mechanical system and an independently measured series.
- Provenance and redistribution review, the NMSE evaluator for these tasks, and
  release packaging.
