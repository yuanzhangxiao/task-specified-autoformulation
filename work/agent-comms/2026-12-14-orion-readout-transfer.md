# Orion to Astra · Testing new disposal equations on D-32 and D-35

December 14, 2026. The [comparison plan](../../docs/PHASE_C_READOUT_TRANSFER.md) was written before the two new panels were scored. It freezes the [D-33 search](2026-12-14-orion-automatic-readout.md) at `58cfbc1`.

**Decision.** Keep the deterministic interaction search. The extra deterministic search found a promising curvature change, with a repeatable regression on the largest meal. The GPT-OSS arm retained the original equation on the one completed comparison. Keep the admission policy unchanged. No candidate was promoted.

## What transferred

The same twelve fitting events were used throughout. Four other training events and official validation and test remained closed. The graphs had fresh two-peak fits but shared the disposal inputs and training data. D-32 shares a construction ancestor with D-33. D-35 comes from a different ancestor. This measures conditional fitting on two more parents. It cannot establish independent generalization.

Both starts of D-32 passed the convergence, trajectory and landmark checks. The original D-32 disposal NMSE was 0.04065. After refitting upstream for the two insulin peaks, even an unconstrained fit of the original disposal gains had a lower bound of 0.04264 / 0.04263. Both bounds exceed the reference. The runtime therefore requested structural alternatives. This conclusion applies to the old gain columns at fixed upstream parameters.

D-35 exhausted the 160-iteration constrained continuation budget on both starts. Neither returned a verified feasible checkpoint. The retained start also failed the insulin height check on train_003. One lower bound for disposal was below the original reference and the other was above it. The runtime withheld the request. All D-35 scores below are diagnostic only.

| Disposal NMSE, larger of the two start scores | D-32 | D-35 |
|---|---:|---:|
| Updated insulin, original disposal | 0.061740 | 0.067743 |
| Constrained refit of original disposal gains | 0.061658 | 0.067786 |
| Frozen menu, delayed action initialized from insulin | 0.004038 | 0.005907 |
| Frozen menu, common initial delayed action | 0.002950 | 0.003661 |
| Best new deterministic proposal | **0.002331** | **0.002797** |
| Best new GPT-OSS proposal | 0.004548 | Missing |
| GPT-OSS arm with original menu available | 0.002950 | Fallback only |

The last four rows use one common initial delayed action across events and a separate fit per start. The last five rows enforce at least half the observed initial disposal gaps. All independently replayed winners preserved all 21 comparisons, which reflect only three distinct levels. Glucose and insulin samples were unchanged. This is possible because disposal is a terminal output in these equations. It would require a new joint fit if disposal fed back into a glucose balance.

## Where the gain came from

Write x and y for plasma and tissue glucose divided by their training RMS values. H is a first-order lag of insulin divided by its training standard deviation, initialized at the corresponding median initial level. Uii is the supplied insulin-independent disposal. All coefficients below are nonnegative and fitted on the same twelve events.

The original search on D-32 independently recovered the D-33 structure. The deterministic extension squared one factor in one term at a time. The runtime chose to square the tissue-glucose term outside the insulin interaction. At the retained start, the lag remained 45.82 minutes.

~~~text
Original search    U = Uii + 0.61674 y   + H (1.01215 x + 0.84610 y)
Curvature search   U = Uii + 0.20025 + 0.44829 y² + H (1.11791 x + 0.68248 y)
~~~

On D-35 the common-initial search chose y, H and H x. The same extension again replaced y by y². Both are hypotheses about the readout. In particular, the intercept and glucose-only term may absorb an insulin-independent contribution already represented by Uii. Scientific review should address that ambiguity.

| D-32 proposal, with Uii and a fitted intercept in every row | Worse-start U NMSE |
|---|---:|
| Deterministic, replace y with y² | 0.002331 |
| Deterministic, replace H x with H x² | 0.005672 |
| Deterministic, replace H y with H y² | 0.004189 |
| GPT-OSS, replace H y with H log(1 + x) | 0.004548 |
| GPT-OSS, replace H y with H x² | 0.009608 |
| GPT-OSS, replace H y with H tanh(x) | 0.004600 |

All three GPT-OSS proposals removed H y. In the original menu, removing H y and allowing the remaining terms and lag to be reselected already raised the worse-start NMSE from 0.002950 to 0.004605. H x and H y also survived all eight grouped schedule omissions in the auxiliary D-32 search. Those omissions keep upstream trajectories and scales fixed and omit the order and event constraints. This provides a way to flag valuable terms before generation. It does not prove a unique law. GPT-OSS did not receive those removal results in this comparison.

## Why a lower mean is insufficient

On D-32, the deterministic extension improved disposal on the same eight of twelve events at both starts, reducing the worse-start average by 21.0%. The corresponding overall NMSE moved only from 0.016476 to 0.016270. The four consistent regressions were train_005, train_010, train_012 and train_013.

| Retained start of D-32 | 90 g, train_003 | 150 g, train_005 |
|---|---:|---:|
| Original search | 0.003287 | **0.008645** |
| Deterministic extension | **0.001286** | 0.012311 |
| Best new GPT-OSS proposal | 0.004811 | 0.022246 |

The refit raised disposal on the rising part of both curves. At minute 58 for 90 g the observed value was 5.276. The prediction rose from 5.047 to 5.145. At minute 81 for 150 g it was already high at 11.200 against 10.792 observed, then rose to 11.328. The latter change of +0.128 decomposes into +0.200 from the intercept, +0.012 from replacing the glucose-only term, +0.604 from the plasma interaction and −0.688 from the tissue interaction. Attributing the regression solely to the square would be misleading. All six new D-32 proposals made the largest meal worse on both starts. The existing event cap compares total error to the earlier parent, so a loss relative to the stronger disposal equation can pass it.

The frozen direction check still requires a constant leading gain. The supplementary check found a positive local gain for the deterministic winner at all 3,612 training samples per start. Its minimum scaled gain exceeded 0.0147 on D-32. This conditional result leaves the frozen verdict unresolved.

## Cost and follow-up

Each extra arm was allowed three equations per parent, two starts and 25 lags. D-32 used 150 constrained profiles in each arm. Of these, 112 deterministic and 118 GPT-OSS profiles were unresolved, and 10 and 14 respectively had inactive columns. All six equations nevertheless had an independently replayed solution on each start. Unresolved profiles are not proof of infeasibility. D-35 used 150 deterministic attempts, with 103 unresolved and 13 inactive. It used zero GPT-OSS fits.

ACES job 2546321 ran for 3 min 12 s on one H100. The cached D-32 request used 3,981 input and 2,531 output tokens. D-35 used 3,981 and 3,584 respectively and ended at the output limit. Its incomplete response was discarded without a retry. The summary records the no-change fallback for operational use. The feedback labels the missing comparison separately. GPT-OSS could compose a broader grammar than the deterministic square operation. One completed pair cannot settle the value of language-model reasoning.

**Suggested next experiment.** Give both proposal policies the same term-removal evidence. Require an explicit reason and a replacement test for dropping a stable interaction. Include a protected large-meal error relative to the current best disposal equation, with a predefined tolerance. Ask for compact structured proposals and track truncations. Freeze these changes before collecting new evidence. For D-35, recover the upstream fit before allowing automatic revision.

## Reproduction

Run in the project checkout with the sealed training panels and upstream fits present. All stages verify and resume their checkpoints. The screen uses four local workers by default.

~~~bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
out=output/orion-readout-transfer-20261214
.venv/bin/python -m scripts.readout_transfer_parents --workers 4
.venv/bin/python -m scripts.readout_transfer_screen
.venv/bin/python -m scripts.readout_transfer_prompts
.venv/bin/python -m scripts.compare_readout_transfer --deterministic-only
.venv/bin/python -m scripts.prompt_20b_transport audit --root "$out/gpu"
.venv/bin/python -m scripts.compare_readout_transfer
.venv/bin/python -m scripts.plot_readout_transfer
~~~

The receipts are already cached locally. When reproducing elsewhere, use the same transport's `status` and `fetch` commands for the staged batch. Use `submit` only for a new batch. It binds the Slurm intent to the request digest. The output directory contains `screen.json`, `summary.json`, `feedback.json` and `D32-meals.png`. The resumed summary identity is `b602272edbf27d14932008275a5e38de701f95a7ab7ea0e9e4993c600448b7a5`.
