# When does an incorrect trajectory rule out a useful approximation?

26 December 2026 · Training-only diagnostic following the [joint construction comparison](PHASE_C_JOINT_CONSTRUCTION_RESULTS.md). This is a post hoc robustness analysis. It leaves the registered search, selections, forecasts and evidence ZIP unchanged.

**Excluding an exact explanation and excluding a competitive prediction are different decisions.** On the earlier hybrid roster H, the pre-fit screen would have excluded 64 of 180 attempted starts from exact reproduction. The quantitative bound below excludes only 18 from the final numerical tolerance. For the remaining 46 it is inconclusive. This does not mean any of the 46 would have won. None of the 64 actually entered the final band with its original fit.

In particular, a missing feedback path preventing two trajectories from exchanging order does not tell us how expensive it is to miss that crossing. A small discrepancy may cost almost nothing in average error. Conversely, an equation can obey the required pathways while missing a trajectory badly.

## A quantitative check

Consider a deterministic ODE with unique solutions, a complete dependency graph, a common hidden initial state, exact measured starts, and a fixed, known piecewise-linear interpolation of supplied inputs. Coefficients are shared across events. Let there be \(N\) events, \(K\) post-start times on a common clock and \(d\) outputs. For output \(r\) the stored training standard deviation is \(s_r>0\). The training loss is

\[
L = \frac{1}{dNK}\sum_{r=1}^d \sum_{j=1}^{N}\sum_{k=1}^K
           \frac{(\hat y_{jrk}-y_{jrk})^2}{s_r^2}.
\]

At each time \(k\), group the events with identical input histories through that time, identical fixed covariates and identical measured starts on **all other** outputs. A group may split when the inputs diverge. It cannot merge later merely because instantaneous input values coincide.

**Order condition.** Suppose there is no directed path from output \(r\) through a different state and back to \(r\). Direct dependence of its derivative on itself is allowed. All other upstream states of \(r\) then evolve independently of its initial value, because influence from \(r\) to any such state would close a path back to \(r\). Within the group their initial values and forcings agree, so their trajectories agree by uniqueness. The equation for \(r\) is now the same time-dependent scalar ODE in every event. Two of its solutions cannot exchange order. If their initial values coincide, they must be identical. Even when a return path exists, equal starts for *all* states with equal forcing still impose identical predictions.

**Lower bound.** Within each group and at each time, sort by the initial value of \(r\). For a graph without the return path, minimize the sum of squared residuals over all nondecreasing predicted values, forcing ties for equal starts. When a return path exists, impose only the ties. Add these minima across disjoint groups and times and divide by \(dNKs_r^2\), giving \(C_r\). The relaxation permits separate predictions at every time. It need not correspond to a realizable ODE. Every admissible trajectory is a feasible choice in this larger set, so the minimum is a lower bound on that output's loss.

For example, three events ordered by their starts with observed later values \(3,2,0\) have closest ordered values \(5/3,5/3,5/3\). Their unavoidable total squared error is \(14/3\) at that time. Summing all pairwise penalties would count a single residual more than once.

An independent test can imply a one-sided rate over the admissible state domain. Project each event onto the corresponding monotone sequences with its start fixed and use the same normalization to obtain \(M_r\). Take \(M_r=0\) absent this restriction. Since the two bounds use the same residuals, their maximum is safe and their sum generally is not. Thus every admissible model in the class satisfies

\[
\boxed{L\ \ge\ B = \sum_{r=1}^d\max(C_r,M_r)}.
\]

The bound is sharp for each separate order projection, and can be loose for a shared ODE. The program pools adjacent blocks with reversed means, weighting tied starts by their multiplicities. It uses integer units for the stored binary floating point observations and rational arithmetic for the squared residuals and normalization. The 486 small projection tests compare against exhaustive enumeration of all consecutive partitions. The guarantee concerns solutions obeying the continuous model and sign assumptions. It does not certify solver truncation error or infer an observation-noise law.

For a fixed target, the grouping and projection can be prepared once for the entire search. Refining prefix labels by the new input vector avoids repeatedly comparing the full histories. With a fixed channel layout the cost is \(O(KN\log N)\) comparisons per target with ordinary dictionary operations, plus the cost of rational arithmetic. Each candidate then uses only structural tests and the precomputed scalars. This statement does not bound the cost of enumerating graphs.

## What the fitter could skip

Let \(U\) be the smallest eligible training loss recorded so far, and let \(a(U)=U+\max(10^{-4},0.05U)\) be the registered numerical threshold. If \(B>a(U)\), the continuous model cannot enter this numerical band. As additional fits reduce \(U\), the threshold can only decrease. There is no exclusion at equality. Without an incumbent there is no numerical threshold. A comparison to a recorded numerical fit treats that threshold as given. To certify the incumbent for an exact ODE one would additionally need an upper bound on its integration error.

The following counts refer to the 20 attempted starts per system of H, in the saved invitation order. The running threshold uses only earlier eligible results. The final threshold uses all the original H fits and serves as a retrospective reference only.

| System | Exact reproduction excluded | Outside incumbent band at outset | Outside running band | Outside final band |
|---|---:|---:|---:|---:|
| Glycolysis | 10 | 0 | 0 | 0 |
| Inhibitory reaction | 10 | 2 | 2 | 2 |
| Josephson junction | 12 | 0 | 4 | 12 |
| Respiration | 8 | 0 | 0 | 0 |
| Open trimolecular reaction | 12 | 2 | 2 | 2 |
| Pumped laser | 10 | 0 | 0 | 0 |
| Binocular rivalry | 0 | 0 | 0 | 0 |
| Epidemic | 2 | 0 | 2 | 2 |
| Chemotaxis | 0 | 0 | 0 | 0 |
| **Total** | **64** | **4** | **10** | **18** |

For the junction the order bound was 0.025896 against a final cutoff of 0.002958. For glycolysis it was 0.001524 against 0.002699. Both systems had order reversals. Only the junction bound was strong enough to rule out those graphs from the final numerical band.

The ten running exclusions accounted for **359 of 6,278 sensitivity evaluations** (5.7%). This is potential numerical work avoided in a sequential replay. Both methods actually ran the full budget. The joint search J had already removed the corresponding exact incompatibilities and the new bound gave no additional exclusions among its 180 starts. All 327 eligible H endpoint records and 326 eligible J records were at or above the respective bounds, counting shared and recovered fits as recorded in each arm.

**Protect the scientific alternatives.** Two of the 18 starts ruled out of the final H numerical band still passed the extracted scientific checklist. A search retaining distinct hypotheses should keep separate criteria for fitting those alternatives. No numerical threshold alone shows that a mechanism is wrong. In noisy data or with unobserved trajectory-specific starts, this particular audit declines to apply its clean-data argument.

## Replay

The command reads only full training records and the sealed training selection. It produces a separate summary and a row for each fitting slot. Rerunning verifies the per-system receipts.

```bash
jo=output/joint-construction-20261226
python -m scripts.joint_construction.tolerance_audit output "$jo" 3c20ca1381a5a3423817e319ae46da3d8c7dc5e0d26d3d30f6b291b1da39ec90
```

The training audit is saved in `output/joint-construction-20261226/tolerance/`. Its canonical summary digest is `fe48241607633a4732ef55cb2e74e4d8e716af6d342288e3e25a08ab98f259c6`. The original commands, environment and required ledgers are listed in the [replay guide](PHASE_C_JOINT_CONSTRUCTION_REPLAY.md).
