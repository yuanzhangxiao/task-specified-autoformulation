# Did the changes address the earlier failures?

31 December 2026 · two retrospective comparisons on known synthetic systems

[Design](PHASE_C_ROBUST_TRANSFER_PLAN.md) · [Replay](PHASE_C_ROBUST_TRANSFER_REPLAY.md) · [Accounting](PHASE_C_ROBUST_TRANSFER_LEDGER.md) · [Separation of checks](PHASE_C_ROBUST_TRANSFER_DIAGNOSTICS.md)

**Every previous persistence failure improved on panel 2. The benefit
was concentrated in four distinct schedules.** Panel 1 had no primary
failures and its original forecasts were identical after enabling the
backup. The simpler models used fewer parameters on both panels, with
mixed effects on prediction.

We knew the prior results when developing the method. We replayed
every system in each study separately. No outcome was used in an
individual decision. The joint comparison used the original model
proposals, loss scales and fitted checkpoints. The additional policies
made no new language calls. The [first panel](PHASE_C_SCRATCH_TRANSFER_RESULTS.md)
and [second panel](PHASE_C_PROTECTED_FUNCTIONS_RESULTS.md) each have
48 systems in 24 families, with 12 training and four subsequent
events per system. Each policy below ran with the same three proposal
repetitions. Each mean includes 576 forecasts. Identifiers such as s23
are local to a panel. Do not pool these results or interpret them as
independent confirmation on new systems.

## Why an impossible history could survive an earlier check

Astra replayed the old [pointwise and aggregate checks](../src/autoformalism/research/discovery_checks.py)
on the unchanged **library winners**, prior to the extra graph work.
The following is a retrospective application of the earlier checks.
The previous constructor had enforced the declared formal roles and
examined changes of functions on existing arguments. It did not use
the result of this empirical check to add a missing driver. See
[the detailed distinction](PHASE_C_ROBUST_TRANSFER_DIAGNOSTICS.md).

| Earlier five on panel 1 | Fitted models with a conflicting match | Mean NMSE floor on those fits | Would exceed the old 0.10 limit | Sent to deterministic graph repair by routed |
| --- | ---: | ---: | ---: | ---: |
| s09 | 3 / 3 | 0.014974 | 0 | 3 |
| s24 | 3 / 3 | 0.050338 | 0 | 3 |
| s20 | 3 / 3 | 0.121263 | 3 | 3 |
| s30 | 2 / 3 | 0.103946 | 2 | 2 |
| s22 | 3 / 3 | 0.154476 | 3 | 3 |
| **Total** | **14 / 15** | | **8** | **14** |

For s09 the floor is about 41% of the fitted training error of 0.03647.
It can matter greatly without exceeding 0.10. The third s30 model has
a zero floor. A lower bound below a threshold cannot certify
that a model can meet it. A positive floor also cannot prescribe an
equation that repairs the discrepancy.

On all 288 library winners across these **two earlier panels** the
earlier and current projections agreed within 1.67e−16. They would
not necessarily agree on different measured starts or time grids.
There were 67 pointwise conflicts, 18 aggregate exclusions and 61
material single-input witnesses. The intervening routed method sent
58 for graph repair. The other three had an added function and stayed
on the inherited route. The new continuation inspected all eligible
winners, including those with an added function, before further fits.
At that later stage it found nine and eight material witnesses on
panels 1 and 2, respectively. Different stages have different winners.

The local independent replay is in
`output/astra-robust-transfer-20261231/audit/equality.json`, raw SHA-256
`c84a04f7267483c8edc2393ee054a91e8f0cdbd7f9a8d2c4849c7580e80695be`.

### Inspecting the training examples

The [initial queue audit](PHASE_C_ROBUST_TRANSFER_INTAKE_RESULTS.md)
checks whether the history bound was already available before fitting
the original proposals. A second, visual check reconstructs the
training predictions of each retained library equation and its actual
routed successor. No curves are refitted. In the replay environment set
the three paths and the protected training digest for each panel as
given below, then run

```bash
"$PY" -m scripts.robust_transfer.witnesses "$DEST/MISSING_INPUTS.html" \
  --study "Earlier panel 1" "$P1" "$R1" "$X1" "$PROTECTED_PIN1" \
  --study "Earlier panel 2" "$P2" "$R2" "$X2" "$PROTECTED_PIN2"
```

There are 41 and 29 individual input-to-target examples on 38 and 29
fits, respectively. Each displays the largest observed gap among
matched pairs for that missing dependency. The original model gave
exactly equal predictions throughout every displayed matched interval.
For example, on panel 1, s09/s0 at time 8, observations −0.33051 and
0.18834 differ by 0.51885. Every common forecast therefore misses one
by at least 0.25942, yet the original graph's overall training NMSE floor
is just 0.014974. The routed fit gives −0.23642 and 0.22701 at that time.
This is an illustration on known training events. Its fitted NMSE of
0.015241 still exceeds the lower bound of the original graph, which
does not imply that an original-graph fit can ever reach that bound.

## Scored alongside the originals

Mean post-start NMSE, normalized by population variances on training
data. Lower values are better.

| Method | Panel 1 | Panel 2 | Constant forecasts on panel 2 |
| --- | ---: | ---: | ---: |
| Frozen hybrid | 0.029879 | 0.147406 | 12 |
| Earlier routed search | 0.016248 | 0.074304 | 12 |
| Same model, archive only | 0.016248 | 0.061033 | 4 |
| Same model, numerical filter only | 0.016248 | 0.034618 | 0 |
| Same model, ordered backups (shield) | 0.016248 | 0.035582 | 0 |
| Extra fitting on the original graph (polish) | 0.016318 | 0.101528 | 14 |
| Plain input link when justified (direct) | 0.016318 | 0.101528 | 14 |
| Permit reductions (compact) | 0.016353 | 0.071476 | 12 |
| Reductions and ordered backups (combined) | 0.016353 | 0.032754 | 0 |

| Paired contrast | Panel | Better / tied / worse systems | Material gains / losses | Change in mean | Family resampling range |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shield vs routed | 1 | 0 / 48 / 0 | 0 / 0 | 0% | [0%, 0%] |
| Compact vs direct | 1 | 6 / 29 / 13 | 0 / 0 | +0.22% | [−0.03%, +0.80%] |
| Combined vs routed | 1 | 7 / 26 / 15 | 0 / 1 | +0.64% | [−0.02%, +1.34%] |
| Shield vs routed | 2 | 3 / 45 / 0 | 3 / 0 | −52.11% | [−73.14%, 0%] |
| Compact vs direct | 2 | 16 / 25 / 7 | 3 / 0 | −29.60% | [−74.06%, −0.02%] |
| Combined vs routed | 2 | 22 / 20 / 6 | 5 / 0 | −55.92% | [−75.12%, −8.67%] |

Material changes must exceed both 0.0001 and 5% of the comparator.
The ranges use the middle 95% of 20,000 paired resamples of intact
families. They describe sensitivity to the sampled families. A system
with the same failed schedule across three repetitions counts once in
these comparisons.

## The twelve failures

A primary with an invalid constrained state had been replaced with its
measured starting values for the **entire** schedule. This stayed in
the score. On panel 2 the twelve substitutions across three systems
accounted for 58.59% of the routed policy's total NMSE. Astra independently
reintegrated the failing models and checked negative states at scheduled
times. Increasing integration accuracy would not make them admissible.

| System / schedule | Earlier constant | Archive policy | Filter policy | Ordered policy | Ordered source |
| --- | ---: | ---: | ---: | ---: | --- |
| s11 / 0 | 0.732317 | 0.218244 | 0.134965 | 0.134965 | Numerical filter |
| s37 / 1 | 0.904971 | 0.581825 | 0.396764 | 0.581825 | Earlier qualified equation |
| s39 / 1 | 3.085848 | 2.366994 | 0.179667 | 0.179667 | Numerical filter |
| s39 / 3 | 3.635436 | 2.643488 | 0.027425 | 0.027425 | Numerical filter |

Each row averages three repetitions. Archive only still used persistence
on four of the six s39 forecasts. The ordered policy reduced the error
of the twelve original failures by **88.95%**. The other 564 replies
matched exactly. s39 accounted for **87.62%** of the reduction across
the whole panel. The filter alone performed better than the ordered
policy on s37 and tied on the other three schedules. Earlier qualified
equations need not make the most accurate backup. No backup received
scientific credit. There were 452 supported forecasts for both routed
and combined, with no individual loss or gain of support.

## What simplification contributed

| Panel | Smaller models / 144 | Distinct systems | Total hidden states | Processes | Coefficients |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 70 | 25 | 210 → 198 | 1,375 → 1,281 | 1,786 → 1,670 |
| 2 | 66 | 26 | 212 → 204 | 1,403 → 1,327 | 1,798 → 1,707 |

Each size comparison uses the routed model and the compact primary.
The full-sized direct search did not select any new input connection
on these panels. The compact search accepted one in all three runs
of a single system on panel 2. The candidate pool and starts differ
once we allow deletion, so a policy difference alone cannot establish
the necessity of a particular term.

* **Panel 1, s24.** The larger matched discrepancy was in the second
  output. The automatic rule connected the missing input there. Its
  smaller candidate failed the companion-output protection. In the
  [separate audit](PHASE_C_ROBUST_TRANSFER_ACTIVITY_RESULTS.md), deleting
  an almost constant state in a rejected graph with an input to the
  *first* rate took training loss from 0.11553 to 0.00693. Both outputs
  are in a feedback loop. The history test diagnoses an inaccessible
  input, without locating the correct receiving rate. No forecast was
  credited for that separate training check.
* **Panel 1, s33.** The one material combined loss increased system
  NMSE from 0.065781 to 0.069161. Polish and direct also reached
  0.069161, so the change was already present before simplifying.
  The equally budgeted compact vs direct
  comparison had no material setbacks. A decrease in training loss
  did not guarantee better transfer.
* **Panel 2, s23.** Adding the second input left a hidden state with
  negligible variation in its effect. Deleting that state and its two
  incident processes gave a three-coefficient measured equation. In
  normalized coordinates its fitted rate was approximately
  \(y'_1=-0.241458 y_1+0.188138 u_1-0.081602 u_2\). The automatic
  procedure reduced forecast NMSE from 0.126707 to 1.44e−16. Accuracy
  on these schedules does not establish physical absence of a latent.
* **Panel 2, s40.** In two repetitions refitting the full graph reduced
  training NMSE from 0.03715 to 0.00952 but produced a negative second
  output on schedule 3. The smaller candidate dropped an additive
  constant in that rate, jointly refit and passed at training NMSE
  0.01021. This system accounted for 90.69% of the compact advantage
  over direct. Against the original routed baseline the improvement
  was only 0.00861 in system NMSE.
* **Panel 2, s12.** Compact displaced two full-size restarts and
  selected the first full-size fit. Its gain of 0.00743 against direct
  came without adopting a cut. The effect against routed was negligible.

The panel 2 comparison decomposes in the registered sequence below.
Each entry is a change in **overall** mean NMSE. Added restarts on
the original graph increased it by 0.027224. Allowing the plain link
changed it by −0.00000012. Allowing reductions changed it by −0.030052.
Adding backups changed it by −0.038722. The net was −0.041550. Comparing
compact to routed directly gives only a 3.81% reduction. Counting the
29.60% gain over direct as a gain over the original would be misleading.

## Work and replay

Both panels had 144 eligible differential models. Each of the three
graph policies allowed 432 additional nonlinear starts per panel,
with at most 108 objective calls and two audits per start.

| Policy | Calls 1 / 2 | Audits 1 / 2 | Additional screening rollouts 1 / 2 |
| --- | ---: | ---: | ---: |
| Polish | 20,723 / 19,182 | 855 / 817 | 0 / 0 |
| Direct | 20,605 / 18,602 | 855 / 817 | 54 / 15 |
| Compact | 14,341 / 13,899 | 840 / 830 | 971 / 936 |

Exact duplicates of starts and fits were shared across policies. The
physical additional work across the comparison was 746 / 744 starts,
33,074 / 31,187 objective calls, 1,465 / 1,424 endpoint audits and
337 / 367 ablation rollouts. The two panels considered 3,945 / 3,834
archived fits and used 7,056 small linear solves each. Those linear
systems and screening rollouts are separate from the optimizer counts.
No language calls were repeated.

For each panel we replayed the training choices and all 2,400 forecast
files in reverse order and matched the inherited 1,392 files exactly.
Astra independently verified the scores. The following are local paths
and identifiers for the [replay commands](PHASE_C_ROBUST_TRANSFER_REPLAY.md).
A digest without a SHA-256 label is the content identifier stored
by the corresponding artifact reader. Keep data and model-call logs
outside Git.

### Panel 1

```text
P, R, X, Y                    output/astra-scratch-transfer-20261230 output/orion-scratch-transfer-20261230 output/orion-protected-transfer-20261230/retro output/orion-robust-transfer-20261231/early
Protected training            41b1843829bd57778c41c6fe1c4dd0481e8bab60f54ead28443a26d626a47e77
Earlier evidence              ab7dfda5a96511e6a3f3f1f602617b973bc85f3c6899fa636d0516aceacd77e0
Inherited submission SHA-256  03fc62d1d95b20ef7ec226a52a75b01c082bca4905e6be6b0201941a3f1f3252
Training                      29a4a629a253fa1a118502c2f0528aac322b7e7d3fbbdf5dd9d9cb731e8be617
Training SHA-256              2d7dbf9a80d21eb1fcc92e57d427d408d5faaf1d76dc3bd2e89032739846cda0
Training audit                af6afde31bf9275fa0cb818e43d023a5ee296f7b3db87ec7e8b65ff1223c6f4c
Profiles                      79b30dd8f4bdcc2d854947bc0823ef9d6e492a243e481e88acc634a52805249f
Forecast lock SHA-256         2e6128a055edd63a69fa0eff2ac7338193fbc3387562c4678115ee25b3611b7d
Reference SHA-256             de32042834d25b10f07f6a7a7b9509d4e4bfa65832b2eb7ffe78dcc2d70fb926
Scored results                21402b5fc53688e6d12303512c932131e3226b8e533af08a049248a82a6a338f
Ledger                        209b78012f0d77f1c4287502f3d90920706989fe4d3619db9fef276bd025ee34
```

### Panel 2

```text
P, R, X, Y                    output/astra-protected-transfer-20261230 output/orion-protected-transfer-20261230/base output/orion-protected-transfer-20261230/primary output/orion-robust-transfer-20261231/later
Protected training            be2fe049e2e23226431dd16277ebdd81497284af19ebc1686c9947268047918a
Earlier evidence              41c4a3dbd33d6dae591e7f65f9744e1a882617b7eae93cf29ae6fced1d3063cf
Inherited submission SHA-256  f8aa23068e9d91d74c6036c55c14070f656d713d8662193300868e2363754f92
Training                      03feddabcf46643d54596c71bd477c82067f6cb7b6d266cdc7543832b18496d7
Training SHA-256              5e1fd48b1521fa38d1233dd530bf6e5bc3e6d59356cc725d99d28fd71346d46c
Training audit                7318b77247c2f742904351a15ac1715be821aae04ad833a7723b961a255b3d32
Profiles                      cf9f5691996a4b5443f943aeb7001607f9cc107a7e2cc6ec80a2758060139a0a
Forecast lock SHA-256         f8c6a8bab9e53c5d35d0c75787573c2961ab9065307554c0c6d1352a1099fdfc
Reference SHA-256             6296c0545b40b6164a7a346b370d8d6fb14eeb112cd4f5fc83cf0888922f82b0
Scored results                478df13d379b6335f8b4cf4cb556c15e93979cf70238d97b8e33ec90728853cf
Ledger                        9630c2925eb08cd195a7396d6104ca92cac35199f466ee073f0d2035002aa1a6
```

### Inspecting either panel

After replay or with the externally verified analysis files still in
place, use the identifiers above. Repeat the `--study` option to include
more than one panel in a single offline viewer or ZIP archive. Results
are always grouped by panel.

```bash
"$PY" -m scripts.robust_transfer.report "$DEST/comparison.html" \
  --study "$TITLE" "$P" "$Y" "$RECOUNT" "$PROFILES"
"$PY" -m scripts.robust_transfer.tables "$DEST/comparison.zip" \
  --study "$TITLE" "$Y" "$LEDGER"
```

The archive includes absolute differences and ratios on the natural
fractional scale. Multiplying a relative difference by 100 gives its
percentage value. Fit counts are per policy and include shared work.
Do not sum the 50 records for a physical cost. A missing field denotes
an inapplicable quantity. The two-panel archive was independently
checked by rebuilding each event, run, system and policy aggregate
from all 28,800 per-output scores.
