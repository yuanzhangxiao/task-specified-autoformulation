# Forecast robustness, reduction and cost records

31 December 2026 · [Interpretation](PHASE_C_ROBUST_TRANSFER_RESULTS.md) · [Design](PHASE_C_ROBUST_TRANSFER_PLAN.md) · [Replay commands](PHASE_C_ROBUST_TRANSFER_REPLAY.md)

Astra prepared 48 fresh systems in 24 paired families with 31 distinct
graph topologies under role-preserving relabeling. Each packet had
12 clean fitting events, two supplied signals and one or two measured
outputs. Four new schedules formed a crossed intervention at a common
observed start. The second input could be mandatory, optional with an
effect or optional with no effect. The fitting procedure received the
public declarations. It had no task-specific rule or key to which
optional inputs truly mattered. Every eligible continuation used
shared coefficients, common hidden preparation and the specified
piecewise-linear input interpolation.

The [previous experiment](PHASE_C_PROTECTED_FUNCTIONS_RESULTS.md)
supplies the policy definitions through `routed`. The new study
reconstructed all policies from scratch on the fresh systems. The
[earlier panels](PHASE_C_ROBUST_TRANSFER_RETROSPECTIVE.md) reused
their own committed proposals and fits. They remain separate. The
prospective protocol and the training and forecast releases were
checked by both agents. No event was omitted or simulated again
to replace an inconvenient result. Reference integration with DOP853
was checked against refined RK4 at every knot, with maximum absolute
difference 1.766e−8 across all states.

## Scores and service

There were 18 methods. Two algorithm-only methods had one prediction
per event. Sixteen hybrid methods had three prespecified repetitions
each, giving 50 labels, 2,400 model records and 9,600 forecast records.
No draw was chosen using results on the other draws. Every method's
score includes all its substitutions. The support column counts
primary rollouts that also passed the public mathematical reading.
There were no missing forecasts.

Column A measures normalized squared error on differences between
slots 0 and 2 and between 1 and 3. Column B uses slots 0 and 1 and
slots 2 and 3. These are paired signal responses under the actual
interventions. Each contrast uses the same target-specific training
variance as the absolute trajectories. Worst is the maximum over
system means.

| Method | Mean | Median | Worst | Input A | Input B | Primary | Archive | Filter | Constant | Supported |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `algorithm` | 1.060851 | 0.315729 | 8.1637 | 1.2123 | 1.1030 | 174 | 0 | 0 | 18 | 150 |
| `algorithm_library` | 0.989366 | 0.178677 | 8.1637 | 1.0992 | 1.0786 | 175 | 0 | 0 | 17 | 151 |
| `frozen` | 0.985153 | 0.315729 | 8.1713 | 1.2415 | 1.0211 | 527 | 0 | 0 | 49 | 454 |
| `library` | 0.940126 | 0.178677 | 8.1713 | 1.1817 | 1.0553 | 529 | 0 | 0 | 47 | 456 |
| `successor` | 0.940085 | 0.178677 | 8.1713 | 1.1815 | 1.0551 | 529 | 0 | 0 | 47 | 456 |
| `reserve` | 0.940080 | 0.178677 | 8.1713 | 1.1816 | 1.0551 | 529 | 0 | 0 | 47 | 456 |
| `protected` | 0.940099 | 0.178677 | 8.1713 | 1.1815 | 1.0552 | 529 | 0 | 0 | 47 | 456 |
| `wide_library` | 0.961034 | 0.208948 | 8.1713 | 1.2496 | 1.0462 | 529 | 0 | 0 | 47 | 456 |
| `wide_llm` | 0.952647 | 0.208948 | 8.1713 | 1.2335 | 1.0468 | 529 | 0 | 0 | 47 | 456 |
| `restart` | 0.930250 | 0.208948 | 8.1713 | 1.1749 | 1.0466 | 529 | 0 | 0 | 47 | 456 |
| `routed` | 0.823208 | 0.065002 | 8.1713 | 1.1555 | 0.8989 | 528 | 0 | 0 | 48 | 455 |
| `polish` | 0.807079 | 0.065002 | 8.1715 | 1.1408 | 0.8839 | 528 | 0 | 0 | 48 | 455 |
| `direct` | 0.807054 | 0.065002 | 8.1715 | 1.1416 | 0.8839 | 528 | 0 | 0 | 48 | 455 |
| `compact` | 0.774758 | 0.059088 | 8.1713 | 1.0661 | 0.8365 | 528 | 0 | 0 | 48 | 455 |
| `backup` | 0.678932 | 0.059088 | 6.0771 | 1.0192 | 0.8626 | 528 | 26 | 0 | 22 | 455 |
| `invariant` | 0.488684 | 0.059088 | 2.8521 | 0.8413 | 0.6101 | 528 | 0 | 48 | 0 | 455 |
| `shield` | 0.464238 | 0.059088 | 2.8521 | 0.7733 | 0.5708 | 528 | 26 | 22 | 0 | 455 |
| `combined` | 0.415789 | 0.050163 | 2.8524 | 0.6836 | 0.5079 | 528 | 26 | 22 | 0 | 455 |

## Registered paired comparisons

The first two rows are primary. The third compares the complete
operational change. Others are explanatory. Compare paired system
means. A tie is within 1e−10 times the largest of one and the absolute
system scores. Material changes exceed both 0.0001 and 5% of the
second method. Negative differences favor the first method.
Family ranges use 20,000 draws of intact family pairs with replacement
(seed 30122026), taking linear 2.5th and 97.5th percentiles of relative
mean change. The last column gives the minimum and maximum **signed
change in NMSE units** across 24 leave-one-family-out comparisons. These ranges
describe sensitivity to the sampled families. They do not establish
equivalence, population uncertainty under an unknown sampling law or
significance across multiple contrasts.

| First minus second | Δ mean | Relative | Lower / tied / higher | Material gains / harms | Family resampling | Omit one family, Δ mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| shield − routed | −0.358970 | −43.61% | 10 / 38 / 0 | 10 / 0 | [−68.13%, −12.58%] | [−0.374577, −0.207987] |
| compact − direct | −0.032296 | −4.00% | 13 / 20 / 15 | 2 / 0 | [−11.39%, −0.0052%] | [−0.033710, −0.013880] |
| combined − routed | −0.407419 | −49.49% | 19 / 20 / 9 | 11 / 0 | [−71.78%, −20.22%] | [−0.425168, −0.258543] |
| backup − routed | −0.144276 | −17.53% | 6 / 42 / 0 | 6 / 0 | [−34.68%, −2.35%] | [−0.150549, −0.102069] |
| invariant − routed | −0.334524 | −40.64% | 9 / 38 / 1 | 9 / 1 | [−67.31%, −6.24%] | [−0.375467, −0.181956] |
| shield − backup | −0.214694 | −31.62% | 6 / 42 / 0 | 6 / 0 | [−57.09%, −2.35%] | [−0.224029, −0.102964] |
| shield − invariant | −0.024445 | −5.00% | 4 / 42 / 2 | 3 / 1 | [−15.80%, +2.08%] | [−0.028801, 0.001814] |
| direct − polish | −0.000024 | −0.0030% | 2 / 45 / 1 | 0 / 0 | [−0.0088%, ≈0%] | [−0.000026, ≈0] |
| compact − polish | −0.032321 | −4.00% | 15 / 18 / 15 | 2 / 0 | [−11.39%, −0.0091%] | [−0.033735, −0.013905] |
| polish − routed | −0.016129 | −1.96% | 9 / 28 / 11 | 1 / 1 | [−11.20%, +4.72%] | [−0.029993, 0.013418] |
| direct − routed | −0.016154 | −1.96% | 9 / 30 / 9 | 1 / 1 | [−11.20%, +4.71%] | [−0.030019, 0.013392] |
| compact − routed | −0.048450 | −5.89% | 14 / 22 / 12 | 1 / 0 | [−20.29%, +0.0004%] | [−0.050591, −0.000488] |
| combined − compact | −0.358970 | −46.33% | 10 / 38 / 0 | 10 / 0 | [−70.26%, −13.95%] | [−0.374577, −0.207987] |
| combined − shield | −0.048450 | −10.44% | 14 / 22 / 12 | 1 / 0 | [−31.29%, +0.0009%] | [−0.050591, −0.000488] |
| combined − frozen | −0.569364 | −57.79% | 31 / 12 / 5 | 24 / 1 | [−76.71%, −32.65%] | [−0.596908, −0.427529] |
| combined − algorithm_library | −0.573577 | −57.97% | 23 / 13 / 12 | 19 / 6 | [−77.28%, −29.49%] | [−0.601304, −0.432090] |
| routed − frozen | −0.161945 | −16.44% | 24 / 17 / 7 | 16 / 3 | [−35.32%, −1.32%] | [−0.182039, −0.096200] |

Across the three repetitions, combined had mean errors 0.420587,
0.413675 and 0.413104. Shield had 0.469068, 0.462070 and 0.461577.
Routed had 0.828849, 0.820949 and 0.819826. The repeated draws share
the same training packets and questions. They are not replications
on new systems.

The [decomposition](PHASE_C_ROBUST_TRANSFER_LEDGER.md) of the
−0.407419 mean difference, in the registered order, gives −0.016129
for further fitting, −0.0000245 for the direct search over further
fitting, −0.032296 for the smaller search over direct, and −0.358970
for applying the backups to compact. The last component accounts for
88.1% of the total improvement in this order. It equaled the shield
effect on the old model in this panel. These policy contrasts do not
identify isolated term effects.

For compact versus direct, selected deletions in 71 fits contributed
−0.019685 to the overall mean. Fifteen other differences among fits
with no selected deletion contributed −0.012611. The other 58 shared
the fitted point. The shared mesh check failed on different requests
for one system, so this comparison gained support on three requests
and lost it on three. There were zero individual support changes
between combined and routed. Compared to frozen, combined gained
eleven and lost ten.

## Fitting and language use

The full comparison collected 675 cached GPT-OSS-120B calls with the
same settings and completion limit as the previous study. Initial
construction requested four proposals per system and repetition.
Of 576 initial replies, 305 parsed, 235 hit the length cap and 36
failed description checks. The function stage requested 18 ordinary
and 81 additional broader proposals, 95 parsed and four offered no
new form. No retries on quality grounds and no job interruptions
were recorded. The collector recorded 10,306.74, 95.77 and 446.54
seconds respectively. Token totals reported by the service were
1,415,284 for initial replies including prompts and 243,158 for
function exchanges. These are service totals across the comparison.

Of the 144 routed runs, 78 used a function request, 25 tried a graph
repair, 11 received numerical restart opportunities and 30 had no extra
invitation or restart.
Of the 25, 16 chose a graph repair. The routed winner used a language
term in 23 of 144 fits on 11 systems. The broader language comparison
selected 31 in 14 systems. The matched broad library and language
methods scored 0.961034 and 0.952647. This difference is small compared
with forecast protection here. It is no basis for a general claim of
superiority or equivalence. The seven additional policies made **zero**
new language calls. Only the algorithm changed graphs. All 50 routed
fits with an added function, deterministic or language-sourced, kept
a function through compact.

Each additional nonlinear slot allowed up to 108 objective calls and
two endpoint audits. These are ceilings. Total starts and calls include
the method's previous search. Screens are fixed-parameter rollouts
before optimization. Term removals check new links or retained function
corrections. Archive checks revisit prior fits for eligibility. Extra
columns are relative to routed. Identical nonlinear fits were physically
shared and charged to every arm that used them. Rows must not be summed as
independent work.

| Method | Total starts | Total calls | Extra starts | Extra calls | Extra mesh audits | Screens | Term removals | Archive checks | Linear solves |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `routed` | 6614 | 426872 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `polish` | 7046 | 445872 | 432 | 19000 | 848 | 0 | 150 | 0 | 0 |
| `direct` | 7046 | 445932 | 432 | 19060 | 848 | 10 | 171 | 0 | 0 |
| `compact` | 7046 | 440792 | 432 | 13920 | 830 | 924 | 166 | 0 | 0 |
| `backup` | 6614 | 426872 | 0 | 0 | 0 | 0 | 0 | 3805 | 0 |
| `invariant` | 6614 | 426872 | 0 | 0 | 0 | 0 | 0 | 0 | 7056 |
| `shield` | 6614 | 426872 | 0 | 0 | 0 | 0 | 0 | 3805 | 7056 |
| `combined` | 7046 | 440792 | 432 | 13920 | 830 | 924 | 166 | 3805 | 7056 |

Across the additional policies, the actual shared continuation ran
747 distinct starts, 30,578 nonlinear objective calls, 1,458 endpoint
audits, 924 screens, 282 term-removal replays, 3,805 archive checks
and 7,056 linear solves. Recorded continuation CPU was 2,352.06
seconds, excluding the preceding search, language calls, verification
and scoring. Compact and direct had equal opportunity caps. They did
different amounts of screening and optimization. The backup changes
also incurred forecast-time work. Including each failed primary, the
shield route recorded 182 rejected attempts before service and the
combined route recorded 201. Neither policy needed persistence. All
144 learned predictors qualified under the internal event-omission
criterion. Earlier equation ordering uses fitted losses, while
filter selection uses omitted-training losses. This ordering is a
tested heuristic, not an optimal comparison of risks.

## Reproduction and traceability

Run the [protected predecessor](PHASE_C_PROTECTED_FUNCTIONS_REPLAY.md)
through its training lock, then the [new commands](PHASE_C_ROBUST_TRANSFER_REPLAY.md).
The protocol commit was `dc10b649`. The executable continuation was
`88baab10`, following the common method at `fd4a9af4`. The later
reports and the training-only embedding check are outside the
executable method identity. The standalone path exposes combined.
The study command includes all comparisons.

A raw SHA-256 authenticates file bytes. Other artifact digests
authenticate the canonical JSON payload before its digest field
is added. The runtime archives remain local. The constructor received only training packets and prompts. The
separately locked forecast stage used the new schedules and observed
starts. Neither stage received reference outcomes.

```text
Registered plan SHA-256        cf663d1fb912be9897d22640380f2383f0a86337891ddd5910280b9feac51f68
Independent plan SHA-256       437ff28cae3124de0d1c8d0c34c2de726c932d856285a661a04a21277f86fd5a
Design SHA-256                 1d1a4108f76b912dd6aea057e4c6e0f194f89e7dc43017bfca919e5a30ba1d98
Manifest SHA-256               e7afc66597b3f7cb4d4a51d96c1729040a8eedb5d25ba3eda282a635d1d1002a
Enrollment                     5a8f3788d3e940660b8d062a8ded60246082fda8fc50191ffa479765e0dabecc
Initial replies                6d99355989d5c06cc874787bee844480d27537e1811948496c3453babe39e97a
Library screens                67786e4d792180ef58f2745199bef4a7a5032dd428684c9f5ea9e96e69ac8ee9
Ordinary replies               47d3d2a789862b63a8e58e3d0c728dfa94c502c70238ad72229e18e9e93deab6
First training                 99043aa7600ee1b8366a4492d252e8eb0f44f09b107762edc0f0f6f6f392631e
Opportunities                  8499fb1713ec96659280d2a7b2ed7cfc26f9180478d9c924ef2a6242c2345a26
Additional replies             ea08bc05d21a48673726247918ad43c75c74b5a16609758dc998bfddee037aa5
P, R, X, Y                    output/astra-robust-transfer-20261231 output/orion-robust-transfer-20261231/base output/orion-robust-transfer-20261231/protected output/orion-robust-transfer-20261231/primary
Protected training            02308f6b8cc1d59974c501a386abbc77bf8369a5ad97ad4219ac871c5cc6402e
Earlier evidence              05c1534a36c18ee9cb72dac51a4b99ef944f1a8d5fbd838662bc5788fca2ad2b
Inherited submission SHA-256  none
Training                      6504549000ee2b478fabbd2f7327a4f81e1cf7d895a9192a2bca53a28c861f96
Training SHA-256              e5bd340c2745c6bb5406d7648afd3cc6dba91c6d775df35535b6421289bfd52d
Training audit                b9a747c1959d9a57882e89b617572ef57137caa2f689675933821b89664df5e9
Profiles                      bab6b17f410273cf3cec1e06a4c48a779aa44bfa4b4df276d61f9493da2f3c4e
Forecast lock SHA-256         aba4d8336f60b1391a2865e265ace95ecff3ebb8967118ced67edf1a2e3ba166
Reference SHA-256             43b8fcfadd6328f4d79f00605bafcc4796855e6a2a4842dcffdc32b2ac189beb
Scored results                421ef747c474ffaeb6341e376fc5e414f2af39cc1548fd1f1e664e749d0e97bd
Ledger                        b178541b86bcb46fa51ff0d7052006429af6f6ad96164b35e5518598166cbd3f
Schedule release SHA-256       a989f58724104f965d0090963d1b338d86be263fa5dca577dd95c3356561c9e2
Independent scores SHA-256     62b8d270ed4449542de3a16064c3fd7a99c926e9a004594b42e48cd0f90a66bb
Numerical audit SHA-256        c2dc980d6e3412700c26f1cda00f15d312d4fe625be0cdbaf020ead06896aa39
Interval witnesses SHA-256     a86af2ec33c40ea2d46a271ae4d51403644cfe1512c3666bf8808065f6b4a7f7
```

After the forecast replay use the [ledger](PHASE_C_ROBUST_TRANSFER_LEDGER.md),
[model profiles](PHASE_C_ROBUST_TRANSFER_DIAGNOSTICS.md),
[final input report](PHASE_C_ROBUST_TRANSFER_PATHWAYS.md) and
[embedding audit](PHASE_C_ROBUST_TRANSFER_EMBEDDING.md). These read
saved data, perform no new optimization and have no input to selection.

The [post hoc training calculation](../scripts/robust_transfer/embedding.py)
has its own immutable receipts in `Y/analysis/embedding`. It uses
the first direct proposal as the larger graph. A different winner
of the direct search is recorded explicitly. The second command
revisits the fits in reverse order.

```bash
"$PY" -m scripts.robust_transfer.embedding "$P" "$R" "$X" "$Y" "$TRAINING"
"$PY" -m scripts.robust_transfer.embedding "$P" "$R" "$X" "$Y" "$TRAINING" --verify
```

| Panel | Exact matches / reductions | Larger graph equals direct winner's family | Inactive latent left in larger graph | All replay checks passed |
| --- | ---: | ---: | ---: | ---: |
| Earlier 1 | 70 / 70 | 70 | 12 | 58 |
| Earlier 2 | 66 / 66 | 63 | 8 | 58 |
| Fresh | 71 / 71 | 71 | 16 | 55 |

In every replay the largest observed difference on matched
state coordinates and in training loss was zero. An inactive latent
alone prevented a clean larger-graph replay whenever a state was disabled.
This comparison does not apply all search policy preferences to the transplanted points. It supplies
neither a new fitted candidate nor a new prediction. The three
`summary.json` artifact IDs in table order are

```text
01fc4c85b2be83e3ad0dc5e276926633278b51ee43f53588dda8f8be6331c25b
5f308ec761dd86cd56f3aa35cc33348a62cbdfb91d830a9b2546020f90b8cbbc
0267a45a8e62ea29ddef2fce8bda8565409d1a758e5259aacca8d85c97396796
```

For the local study set the variables below to the corresponding
verified artifact IDs.

```bash
"$PY" -m scripts.robust_transfer.report "$DEST/REPORT.html" \
  --study "New systems" "$P" "$Y" "$RECOUNT" "$PROFILES" \
  --study "Earlier panel 1" "$P1" "$Y1" "$RECOUNT1" "$PROFILES1" \
  --study "Earlier panel 2" "$P2" "$Y2" "$RECOUNT2" "$PROFILES2"
"$PY" -m scripts.robust_transfer.tables "$DEST/RESULTS.zip" \
  --study prospective "$Y" "$LEDGER" \
  --study retrospective_1 "$Y1" "$LEDGER1" \
  --study retrospective_2 "$Y2" "$LEDGER2"
```

The event-level CSV bundle has 43,200 target records, 28,800 events,
7,200 fits, 1,728 structural comparisons, 54 method rows, 153 paired
comparisons including both input contrasts, 3,672 family rows and
three source records. The interactive viewer is a local, self-contained
HTML file. Both include each panel separately. The [training figure
command](PHASE_C_ROBUST_TRANSFER_RETROSPECTIVE.md#inspecting-the-training-examples)
uses the two earlier panels only.

```text
REPORT.html          84b3ac956cf00cb84379fb93654b0a7f55550d2cb155e14d78cd530a5744888a
RESULTS.zip          da5d1eb8a9ad6be4a1be025078a8efc8706acf9990a5bc077d4404da2f041ba3
MISSING_INPUTS.html  5ee496a5f6de981c2a18d7fa96330814c422877e37db79f9cacb258054b8a2aa
```
