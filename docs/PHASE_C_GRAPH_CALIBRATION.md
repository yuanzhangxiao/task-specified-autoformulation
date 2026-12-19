# How often is the scientific conclusion right?

19 December 2026 · [Statistical model and proofs](PHASE_C_GRAPH_EVIDENCE.md) · [Training-only protocol](PHASE_C_GRAPH_PROTOCOL.md)

**Takeaway.** Distinct interventions improved calibrated probabilities when the true law was included. Allowing unknown noise reduced false exclusions but lost power. When the mechanism family was absent, even a very confident answer could be wrong. The deployment rule never converts a high posterior alone into a correction of the scientific brief.

## Design

Four synthetic events cross two pulses on and off. Each event has 20 post-start observations. Each driver can be absent, current, or filtered through a first-order memory. The nine crosses share a background response. The gains are uncertain Gaussian draws shared across events. Two independent fallible statements describe whether the first driver affects the output and whether the second has memory. Each statement is true with probability 0.8 in the simulation. All predictive updates use that known reporting model. The code integrates the gains before testing the assertions. For scoring, the simulator retains its original label.

Each row below uses 20,000 draws. The three analyses reuse the **same 120,000 draws**. These numbers are deliberately controlled, synthetic diagnostics. They are not calibration estimates for a reactor or a person. The challenge rate measures how often all named explanations consistent with both statements are rejected while at least one named alternative remains. Its denominator here is the subset where at least one statement is wrong. An all-family rejection receives a separate warning. An unresolved statement earns no detection credit.

## Probability accuracy

The Brier score is mean squared error of a predicted probability against the realized zero-or-one truth. Lower is better. The two updated columns use the same nine named branches and differ in their noise laws.

| Design | Before measuring | Independent unit noise assumed | Noise mixture | Maximum difference between joint belief and product of marginals under unit noise |
|---|---:|---:|---:|---:|
| Independently varied inputs | 0.1452 | 0.0704 | 0.0708 | 0.111 |
| Small pulses | 0.1485 | 0.1455 | 0.1456 | 0.022 |
| Identical inputs | 0.1489 | 0.1252 | 0.1254 | 0.198 |
| Correlated errors, lag correlation 0.85 | 0.1457 | 0.1504 | 0.0860 | 0.164 |
| Actual noise SD twice the assumed scale | 0.1477 | 0.1356 | 0.0995 | 0.193 |

The first three score columns refer to the first assertion as a property of the system, before and after measurement. Identical inputs can still inform the combined response or a prior-weighted choice. They cannot identify which identical input caused the response. With independently varied inputs and a matched law, ten-bin expected calibration error was 0.0035. Binning is descriptive.

## Exclusions and power

The nominal simultaneous level of 5% is a chosen risk ceiling. It is **not** the fraction expected to be removed. Column 2 tests equality clauses alone. Columns 3–6 use a fixed flexible multiscale alternative with 10% prior weight. The known-scale procedure assumes independent Gaussian measurements with unit SD. The continuous procedure permits a common unknown AR(1) coefficient and innovation scale, conditioning on each first noisy value. Each method uses its own level, without merging refusals.

| Design | True graph excluded by raw pair test | True family excluded assuming unit noise | True family excluded with continuous nuisance bound | Wrong statement challenged assuming unit noise | Wrong statement challenged with continuous bound |
|---|---:|---:|---:|---:|---:|
| Independently varied | 0.130% | 0% | 0% | 30.09% | 9.05% |
| Small pulses | 0.080% | 0% | 0% | 0% | 0% |
| Identical inputs | 0.180% | 0.005% | 0% | 10.55% | 0.03% |
| Correlated errors | **27.760%** | **7.435%** | 0% | 32.79% | 15.48% |
| Larger noise | **77.325%** | **8.060%** | 0% | 33.94% | 1.87% |

There were zero exclusions of any compatible affine family in the continuous procedure in each of the five covered scenarios. The two-sided 95% exact binomial upper endpoint for 0 of 20,000 is 0.0184% per scenario. With independent inputs, 644 of 7,118 wrong statements were challenged under the broader nuisance bound, 95% interval 8.39–9.74%. Transferring the strong power of the specified-noise test to data of unknown noise would be misleading. A 32-cell continuous refinement left a median 4.47% relative RSS enclosure gap for independent inputs and reduced the mean number of surviving branches from 7.653 to 7.627. It gave no material detection gain here.

For a separate fixed-alternative power check, at standardized separation three, no nuisance parameter and 5% level, the exact prediction was 69.20% and the measured detection was 69.12%. With four free nuisance directions at separation six, the lower bound was 90.84% and detection was 98.05%. This is a simple power control. Its conditions are different from those of the nine-way comparison.

## Omitted family

Both inputs now drive differences of two exponential responses. No named model has the correct response. The outside diagnostic contains multiple response rates per input and a linear drift. Its fixed rates differ from both rates used by the simulator. This comparison is distinct from the more favorable control that places the exact omitted family in the reserve.

* Assuming the known unit noise law, the multiscale comparison rejected all nine named families in **84.45%** of trials. The exactly matched reserve control reached 88.52%. A closed menu with its own prior predictive mixture cannot reject the entire menu by this test.
* The broad nuisance envelope did not reject the entire menu in this setting. The posterior mass of the outside alternative averaged **93.14%**. The latter is relative evidence under the predictive prior. The former asks whether *some* gains and error process in the continuous class can still explain the observations.
* The joint statement was actually true in all these trials. Ignoring the reserve produced confidently wrong answers in 62.52% of all trials. Requiring the full outside-label interval to lie above 95% or below 5% reduced that rate to 1.335%. Only 267 of 20,000 trials then received a confident decision. **Every one of those decisions was wrong.** Abstaining protects coverage-weighted error but cannot certify reliability among decided cases under an omitted family. Do not call the remaining decisions discoveries.

## Search cost

On the first 200 examples per scenario the early-stop policy used a 1% posterior total variation budget and required that all skipped branches be individually excludable as well. It skipped 649 of 1,800 marginal evaluations under independently varied inputs, 388 with identical inputs and zero with small pulses. Across all six scenarios it skipped 3,831 of 10,800 evaluations. The largest realized missing mass was about 0.00102. No claim interval missed its exhaustive value by more than $5\times10^{-14}$. This count is a replay against exhaustive scores. Projection costs are still paid. It is **not** a measured speedup of a nonlinear fitter.

## Reproduction

```bash
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
root=output/graph-freeze-20261219
python -m scripts.graph_release.calibration --root "$root/calibration-v2"
python -m scripts.graph_release.stress --root "$root/stress"
python -m scripts.graph_release.continuous_audit --root "$root/continuous"
```

The registered controls and tests use fresh files per scenario and verify their input and code identities at resume. [Matched trials](../scripts/graph_release/calibration.py) · [Noise comparison](../scripts/graph_release/stress.py) · [Full continuous comparison](../scripts/graph_release/continuous_audit.py).
