# Benchmark expansion: development generator

25 December 2026 · Development only. No frozen data, prompt, split, catalog or
evaluation result changes. Nothing here is a release.

The package `src/autoformalism/benchmarks/expansion/` generates nine driven,
partially observed systems with a canonical and a changed law each. It
produces training-only qualification records, the nine canonical named hard
training manifests and one complete public/private example with a reader
round trip. Large runs and any release wait for review of the exported files,
the observation permissions and the cost.

## Systems

| Key | Field | Commanded input | Measured (hard) | Hidden | Source and changes |
|---|---|---|---|---|---|
| A1 | biochemistry | F6P supply | ADP | F6P | ODEBench 39. Kinetic constant 2.4 → 0.15, nominal supply 0.07 → 0.7, 2 time units per template unit |
| A2 | chemistry | feed rate | iodide | chlorine dioxide | ODEBench 42. Nominal feed 8.9 → 5 (8.9 is past the Hopf point) |
| A3 | physics / electronics | bias current | voltage | phase | ODEBench 43, junction naming. Nominal drive 1.67 → 0.3 (above 1 the phase runs away) |
| A4 | microbiology | nutrient supply | nutrient | oxygen | ODEBench 48. Nominal supply 18.3 → 30 (18.3 oscillates), 2 time units per template unit |
| A5 | chemistry | supply of Y | X | Y | ODEBench 50, constants unchanged |
| A6 | optics | pump rate | photon number | inversion | Unreduced two-state laser (Strogatz §3.3) for ODEBench 12. Synthetic reconstruction with chosen G = 1, k = 1, f = 0.2; above threshold |
| A7 | neuroscience | left and right stimuli | both percepts | both adaptation states | ODEBench 62. Stimulus split per eye; adaptation influence 0.4 → 3, rate 1.0 → 0.1 |
| A8 | epidemiology | contact level | infectious fraction | susceptible, exposed, recovered | ODEBench 63. Transmission 0.28 → 0.45 times the contact level; fixed seed (0.995, 0.002, 0.002, 0.001); days |
| chemotaxis | systems biology | attractant (µM) | kinase activity | methylation level | Tu, Shimizu and Berg (2008) activity model with Shimizu, Tu and Berg (2010) methylation kinetics |

ODEBench equations come from the ODEFormer repository (MIT licence), file
`odeformer/odebench/strogatz_equations.py` at commit `32dd990839ae`. Every
changed constant, input mapping, unit, time scale and equilibrium is recorded
in each system's `provenance` and in the private key. Compare these adapted
driven systems with the original ODEBench tasks only as new tasks.

The easy tier adds the hidden quantity as a second measured target: F6P,
chlorine dioxide, phase, oxygen, Y, inversion, both adaptation states, the
exposed fraction, and the methylation level. Easy and hard share every
simulated trajectory and differ only in measurement access.

## Conventions

- **Input knots.** Each input is the continuous piecewise-linear interpolant
  through the published knots: 601 per event, one sample apart (0.1 template
  units, or 1 s for chemotaxis). A rectangle on [a, b) is defined by its
  sampled values. It ramps over the knot interval before each corner and keeps
  its area. Sines, chirps and exponential attractant schedules are defined by
  their samples. The reference integrator restarts on every knot interval:
  DOP853 at relative and absolute tolerances of 1e-11 and 1e-13, with LSODA as
  the check. Readers and scorers must integrate the same interpolant.
- **Preparation.** Hidden quantities start from one shared preparation in
  every event: the equilibrium at nominal input, the fixed seed for A8, or
  adaptation to zero attractant for chemotaxis. Only declared measured
  coordinates may be shifted, in fixed units: ±0.5 in training, and +0.8 and
  −0.8 in test.
- **Events and controls.** Each system has 16 training, 4 validation and 6
  test events. Every event names its matched control, with the same starts,
  preparation and other inputs, and states whether the contrast varies the
  input or the start. A shifted combined test event has its own private
  shifted control. A7 varies each eye alone, both, neither, opposed and on
  shifted backgrounds. A8 replaces start shifts with contact changes, because
  shifting one fraction would break the unit sum.
- **Changed law.** For A1, A2, A4, A5, A6, A7 and chemotaxis, one physical flux
  is multiplied by 1 + 0.35 tanh³((z − z*)/w) on every balance it enters. This
  factor equals one with zero slope at the computed operating level, so the
  preparation and the local linear dynamics are unchanged; larger excursions
  respond differently. A3 uses a periodic skewed current–phase relation,
  sin φ + 0.3 sin 2φ. A8 adds behavioural feedback, dividing transmission by
  1 + I/0.05.
- **Renderings.** Named presentations use physical names, units and a
  domain sentence without a textbook model name. Anonymous presentations use
  v01… and u01…, with no units, no domain words and a generic preparation
  sentence.
- **Clauses and formal readings.** Clauses state mechanism roles and make any
  required internal route explicit. Each presentation's machine-readable
  reading validates against the frozen task schema. Roles that the predicates
  cannot certify are listed, for example an inhibitory sign or a return toward
  baseline.
- **Withheld consequences.** For each design, one sentence that a correct model
  should predict but no prompt states is stored on the scoring side. It comes
  with a held-out event, its matched control, a window and a predeclared rule:
  match, sign only, miss, weak design or censored.

## Training-only verification

| Check | Result |
|---|---|
| Separately written draft implementation, A1–A6 canonical, 96 training trajectories | agreement within 6e-11 training SD |
| DOP853 against LSODA, all 18 system–law pairs | within 2e-8 training SD |
| Export round trip: public split → project schema and reader → reference law as a project candidate → project simulator | within 2e-6 training SD, all tiers and renderings checked |
| Events finite and in domain (conservation for A8) | 27/27 or 26/26 for every pair |
| Excitation: smallest response to an input or start change | ≥ 0.18 training SD; no weak or zero events |
| Example A1 canonical named hard, read back from disk | train and validation replay within 2.6e-9; resume identical; changed resume refused |
| 5% target noise through the shared generator | realized/declared SD 1.010; exact starts, inputs and clock; resume identical; changed plan refused |

The order-reversal diagnostic reproduces the independent audit for A1–A6:
minimum gaps of −0.2011, −0.07131, −0.4215, −0.5813, −0.04837 and −0.02920.
The changed law keeps a reversal for A1, A2, A3, A4 and A6. For A5 the
reversal nearly vanishes (−0.0113), and its withheld consequence is weak; both
are reported, not removed.

## Reproduce

From the repository root with the project environment active:

```bash
export PYTHONPATH="$PWD/src:$PWD" OMP_NUM_THREADS=1
python -m pytest -q tests/test_benchmark_expansion.py
python -m scripts.benchmark_expansion.qualify --output "$NEW_FOLDER" \
  --template "$PACKET/QUALIFICATION.csv" --draft "$PACKET/checks/qualify_draft.py"
```

The second command writes the qualification record, the filled qualification
sheet, nine training manifests and the sealed example. `--draft` is optional
and runs the independent A1–A6 comparison. The example's `private/` folder
holds the law, hidden trajectories, held-out events, matched controls and the
withheld consequence. Keep it with the scoring side.

## Open items

- A sparse-mask representation is pending. The public trajectory schema
  requires every target on the full clock.
- The held-input assessment panels (A and B), declared measurement scales and
  power calculations are not built. The forecast files must not be relabelled
  as held-input data.
- A7 and chemotaxis have no declared observed-only test. A8 uses a
  monotonicity test instead of the order check.
- Sensor swaps, a pure-renaming control, a second type of law change, the
  scalar verification tasks and an ecology system are not part of this
  package.
- Provenance and redistribution review, fresh evaluation draws, the
  standalone scorer and release packaging remain before any publication.
