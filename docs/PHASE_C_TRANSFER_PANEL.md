# Does a delayed response still work when the input changes?

December 17, 2026 · [Pipeline status](PHASE_C_INTEGRATION_STATUS.md) · [Original diagnostic](PHASE_C_TRANSFER_COMPENSATION.md) · [Trajectory figure](../output/orion-transfer-panel-20261217/cooperative.pdf) · [All responses](../output/orion-transfer-panel-20261217/responses.csv) · [Curve data](../output/orion-transfer-panel-20261217/curves.csv)

**Keep the compensation warning advisory.** On a fresh cooperative system, fitting the source more accurately worsened the receiver on two new schedules. All four response comparisons still met their limits. The warning identifies dependence on the upstream fit. It supplies insufficient evidence to reject the equation.

## What the runtime saw

Four synthetic systems share the same public contract. An input drives a measured source, which acts through a delay on a measured receiver. The runtime receives the measurements and this role assignment. It sees no system label, simulator equations or coefficients. This isolates the numerical and revision stages from natural-language interpretation. The four systems share a graph motif, schedules and scales. They represent a narrow test of transfer across dynamics.

The data generator uses dimensionless time and

$$
\dot x=(1+F(u)-x)/2.5,\quad
\dot h=(x-h)/4,\quad
\dot r=(0.7+1.15R-r)/3.5.
$$

The linear control uses $F(u)=u$ and $R=h$. The three other cases share $F(u)=u/(1+0.08u)$. The cascade uses $R=q$ with $\dot q=(h-q)/4.5$. The cooperative and saturating cases use $R=2h^3/(1+h^3)$ and $R=2h/(1+h)$, respectively. Every hidden stage starts at the observed source level. A separate DOP853 simulation restarts at each input slope change. The linear test also uses an independent matrix-exponential solution.

Training consists of three disjoint on/off pairs with different pulse shapes, amplitudes and starting receiver levels, plus one unforced event with high initial source. Each trajectory has 45 samples. Each new audit pair uses a new starting receiver level and input schedule, either one longer pulse or two pulses. Each comparison changes only the input within a pair. This tests two new interventions on the same driver. Generalization to different drivers, noisy measurements and arbitrary feedback graphs is open.

## Construction coverage comes first

The shared constructor returned 22 shortlisted equations on the linear system and 24 on each of the other three. **Zero of these 94 entries had an eligible isolated delayed path** under the existing recognizer. Entries can repeat across systems. This counts diagnostic coverage only. An unsupported equation may give accurate forecasts.

For the separate fitting study we reused the coupled relaxation generator with zero optional terms and a positive measured level divided by its training mean. The two generated parents per system drive the source directly or through another fitted memory. Both have a delayed source-to-receiver path. These eight parents were additional study proposals, outside ordinary shortlist coverage.

A subsequent training-only [factorial check](../output/orion-transfer-panel-20261217/eligibility.csv) isolates the two choices. Each entry covers four systems and two routes. The numbers count builds, including repeated graphs.

| Signal entering the delay | No optional terms | One optional term | Two | Three |
|---|---:|---:|---:|---:|
| Centered and scaled | 0/8 | 0/8 | 0/8 | 0/8 |
| Level divided by mean | 8/8 | 0/8 | 0/8 | 0/8 |

Here the optional terms let the drive bypass the delayed path and feed the memory back to the source. A source-only swap no longer isolates the effect. Even without optional terms, the recognizer expects a positive multiple of the source within the lag. The centered form has an offset. Both conventions can express a linear transfer with appropriate initializer and intercept changes. Nonlinear transformations can give them different meanings. Preserve the original graph and try the level convention as a separate proposal where justified.

## Locked experiment

1. Fit every eligible parent with two fixed starts for equal target weights and for four times the source weight. Each start gets up to 1,500 residual calls. The search uses four RK4 substeps per sample, with independent replay at four and eight. This study uses the existing numerical kernel and agreement check. It bypasses the broader candidate policy to compare these two objectives directly.
2. Require the retained solutions to match the optimizer endpoints, pass numerical and public checks, and agree in loss within 5% plus an absolute $10^{-8}$ allowance. The equal-weight first start is the fixed reference. A failed equal-weight branch has no fallback to a more convenient reference. Fifteen of 16 objective fits agreed. The filtered saturating parent had one unverified equal-weight rollout, leaving seven of eight parent graphs available.
3. Run the existing [transfer search](PHASE_C_UPSTREAM_RECOVERY.md), then the unchanged compensation check. The latter exchanges only private source coefficients, verifies the full source trajectory and compares the **same** on/off pair. It flags a donor that improves a source feature without worsening the other, yet worsens a receiver feature. The existing change threshold is $10^{-4}$. The six subsequent refit modes have two starts each. Their purpose is to test whether the tradeoff survives fitting.
4. Run a separate stress control on the direct parents. Reduce the receiver gain to 72%, compensate the intercept at the median initial source and compare the resulting fit with a version that raises the source gain by 6%. These are deliberately altered coefficients. They never supply evidence for how often the problem arises naturally.
5. Seal all training cases and their complete forecast lists before scoring new schedules. Include all admitted parent objectives, every individually replayed terminal revision, every accepted terminal follow-up and the labeled source swaps. A passing individual start does not imply agreement across starts. No tuning, ranking or promotion uses the audit. Both future target series are masked after time zero during forward prediction. The scorer uses the frozen training scales, checks both grids and scores the finer grid.

NMSE averages squared errors scaled by training variance, equally across targets and events, after time zero. For each on/off difference, measure relative amplitude error at the time of the largest absolute **observed** response, and the relative Euclidean error over the post-input waveform. A response passes at most 20% amplitude error and 50% waveform error, with an informative signal. Both targets must pass on both schedules.

## New schedules on ordinary fits

The table uses the direct, equal-weight reference. Ranges include every terminal revision admitted by the training checks, including distinct starts. The audit provides no rule for choosing one.

| System | Parent NMSE | Worst receiver amplitude error | Admitted revised endpoints | Revised NMSE range | Worst receiver amplitude error across revisions |
|---|---:|---:|---:|---:|---:|
| Linear | below $10^{-10}$ | below 0.01% | 0 | — | — |
| Cascade | 0.001622 | 3.92% | 0 | — | — |
| Cooperative | 0.018331 | 34.12% | 3 | 0.005426–0.008690 | 11.33% |
| Saturating | 0.003446 | 29.54% | 4 | 0.000714–0.001525 | 6.92% |

The linear and cascade parents already passed. All seven revised endpoints on the other two systems passed all four response checks. They came from **two** parent systems and two nonlinear families. Several starts yielded similar solutions. The filtered cooperative parent still failed both new receiver responses. Its training evidence did not clear the rule for trying a different equation. This is a real coverage limitation. The filtered saturating case remained unscored.

## Why the warning matters

![Two independent pulse schedules and paired responses](../output/orion-transfer-panel-20261217/cooperative.png)

The figure follows the first start of the parallel cooperative revision to show the swap, including the unswapped parent. This is one illustrative endpoint among the three admitted for this system. The two source fits differ in their response to a pulse. The receiver was fitted against the larger source response. Replacing just that input to the receiver leaves it under-responsive.

| Relative amplitude error | Long pulse | Double pulse |
|---|---:|---:|
| Source, initial fit | 9.21% | 8.71% |
| Source, substituted fit | 0.91% | 1.51% |
| Receiver, initial equation | 25.99% | 34.12% |
| Receiver, revised equation | 1.40% | 2.53% |
| Receiver, revised equation with substituted source | 7.24% | 3.84% |

The swap lowered aggregate audit NMSE from 0.006753 to 0.006118 while worsening **both** receiver amplitude errors. The receiver waveform errors also rose from 4.27% and 2.57% to 9.56% and 8.13%. The warning appeared on all three training pairs for both reviewed families in the cooperative system. None of those comparisons lost adequacy. In the saturating system, review of the natural fits lacked a second compatible upstream solution. Absence of a warning there is inconclusive.

### What further refitting established

No further fit on the natural parents qualified. Of 24 attempts, 20 remained unresolved and four converged but violated the original protection for the receiver on the first pulse. Their training NMSE fell from 0.016339 to 0.011424–0.011438. This does not authorize their use. They were excluded from the new-schedule audit.

For example, with the donor fixed, start zero produced the following standardized event loss. The receiver limit was 0.018147464786 plus the existing $2\times10^{-8}$ roundoff allowance. Even a small integration change can consume the remaining margin.

| RK4 substeps per sample | Event loss |
|---:|---:|
| 4 | 0.018147474786 |
| 8 | 0.018147508308 |
| 16 | 0.018147509675 |
| 32 | 0.018147509742 |

The finer grids confirm the excess. Try one bounded retry with an interior margin based on the coarse-to-fine change. Keep the external criterion fixed and account for the work. The separate stress arm found four follow-ups from two modes and two starts on the same cooperative graph. Those reduced audit NMSE by 34–37% relative to the corresponding revised receiver. This demonstrates recovery in a deliberately perturbed example.

## Reproduction

The launcher uses synthetic data only and makes no LLM calls. The experiment has a fresh destination by default in this example. Reuse that destination to verify resume. Changed code or library versions require another directory.

~~~bash
ROOT=$(mktemp -d)
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m scripts.run_transfer_panel train --root "$ROOT"
.venv/bin/python -m scripts.run_transfer_panel audit --root "$ROOT"
.venv/bin/python -m pytest -q tests/test_transfer_panel*.py
~~~

[Training manifest](../output/orion-transfer-panel-20261217/primary/training.json) · [Audit results](../output/orion-transfer-panel-20261217/primary/audit.json) · [Grid checks](../output/orion-transfer-panel-20261217/checks/grids.log)

The recorded run used the library at 97a28730 plus the three new transfer panel modules. An unrelated concurrent change to the shared source tree stopped the first audit before scoring. A snapshot of that exact library reproduced the training digest and allowed the audit to run. A clean second execution and a checkpoint resume reproduced the training manifest and audit byte for byte. The audit contains 43 entries across all arms, including stress controls and diagnostic swaps. Official validation and test data stayed closed.
