# Completing a graph after a path goes silent

2 January 2027. [Prior trial](PHASE_C_INTEGRATED_REVISION_RESULTS.md) · [Registered plan](PHASE_C_GRAPH_COMPLETION_PLAN.md) · [Algorithm and commands](PHASE_C_GRAPH_COMPLETION_METHOD.md)

## Decision

All three remaining s34 assignments passed the registered repair rule. They converged to the same prediction for one system. Of the other 165 assignments, three for s37 improved and 162 kept the identical service. The two changed systems belong to different pairs of related systems. There was no increase in delivered NMSE at the assignment, new command or target level. The results support retaining flawed ancestors for revision, opening previously silent pathways and checking the **completed** proposals. This comparison did not isolate the marginal value of grouped cross-fitting. We have no basis here for declaring the successor frozen.

The proof of a missing response is local to a graph. In the original s34 fit, only \(z_2\) saw \(u_2\). Its only path to the reading passed through \(0.27176 z_2 u_1\) in \(\dot z_1\). When \(u_1=0\) throughout a common-start interval, no choice of the fitted gains on that structure can yield the measured difference. The training lower bound on mean NMSE was just 0.00914. A threshold of 0.10 would have missed it.

The new graph has \(z'=0.18593 u_1-0.09313 u_2-0.20290z\) and includes \(z^2\), \(u_1z\) and \(y u_2^2\) in the output rate. A change in \(u_2\) can now reach \(y\) while \(u_1\) vanishes. This is an explanatory model, with no claim that the physical system has these exact variables. The same intervention test, search, qualification and admission code ran in all assignments. Neither names nor previously scored events are inputs to those decisions.

## Five policies

The 48-system panel has three assignments each. The other 24 systems have one assignment each. All systems were familiar. Astra generated and sealed two **new command designs** independently, one ordinary and one challenging. Four matched commands per design provide 576 distinct system–commands and 1,344 deliveries per policy, including repetitions. A separate replay used the earlier commands. No official benchmark validation or test. The previous language proposals and fitted services are fixed. No new language calls were made.

Each score is the mean squared error after the known start divided by the training population variance for that target including starts. Average targets, commands and repetitions within system, then systems equally. Delivered curves include all substitutions.

| Policy | s34 new | s37 new | 48 ordinary | 48 stress | 48 combined | Other 24 combined |
|---|---:|---:|---:|---:|---:|---:|
| Earlier service | .931202 | .314975 | .083802 | .155519 | .119660 | .014534 |
| Continue old graph | .931202 | .289735 | .083171 | .155099 | .119135 | .014534 |
| Rebuild rate block | .020411 | .004672 | .066722 | .121720 | .094221 | .014534 |
| Union, training selection | .020411 | .004672 | .066722 | .121720 | .094221 | .014534 |
| Union, grouped selection | .020411 | .004672 | .066722 | .121720 | .094221 | .014534 |

The primary comparison is grouped selection against the earlier service. The 21.26% gain on the 48-system panel comes from two systems. The median paired change was zero. A descriptive 95% interval resampling intact pairs is [−0.06985, 0] for the mean difference. Each of the 48 improved forecasts comes from one of 16 distinct commands. The other 1,296 were unchanged. There were 72 lower target scores out of 2,016, with the remainder unchanged. The same counts hold for paired response MSE. The continuation-only arm had a regression on one s37 ordinary command in three repeats and 18 increases at target level. It failed to repair s34.

| System | Earlier → grouped, training | Earlier → grouped, worst training event | Ordinary | Stress | Prior commands, retrospective |
|---|---:|---:|---:|---:|---:|
| s34 | .220609 → .002698 | .872487 → .014582 | .458396 → .004386 | 1.404008 → .036436 | 1.237471 → .016462 |
| s37 | .427585 → .004493 | 1.059729 → .011331 | .369832 → .003977 | .260118 → .005367 | 1.150591 → .008195 |

Primary equations supplied both sides of 14 of the 16 changed commands, accounting for 88.22% of the reduction. On two s34 commands the earlier service had substituted a different equation. There were 12 earlier and six new backup-equation deliveries across all new requests including repetitions. Neither service needed persistence. No existing scientific-support flag was lost. A flag only covers the checked requirements. Six new deliveries gained a flag by using the admitted primary. The prior-command replay had 24 improvements, 648 ties and no higher scores.

## What the fits recovered

* **s34.** All eight obstructed groups gained a visible response of the correct sign at the observed extreme, and all eight improved their squared response error. Across the 16 full training comparisons, all directions were correct and visibility rose from nine to 16. Mean paired error fell from 0.25036 to 0.00340. Hidden states fell from two to one, rate terms rose from eight to 12 and coefficients from 11 to 13.
* **s37.** A parallel-memory candidate raised visibility from 25 to 32 and correct directions from 22 to 28 across 32 full comparisons. Only three of eight originally blocked intervals beat the silent response in MSE and four had the correct sign. Four short intervals had opposite signs with a measured peak about 0.00045 training SD and a fitted peak near 0.02 SD. Mean full contrast error fell from 0.60486 to 0.00109. The fit used two hidden states in both versions, six versus 12 terms and eight versus 14 coefficients.
* **Timing.** Across the 24 distinct changed-system pairs by target on the new commands, signs at the observed absolute maximum improved from 17/24 to 24/24. Absolute peak-time error improved in 15, tied in six and worsened in three, all on s34. The three remaining large offsets were 16–21 samples. For the ordinary first-input change from slot 0 to 2 the observed response peaked at +0.166 at time 13.25. The prediction there was +0.159, but its own largest excursion was −0.171 at 8.25. A test at the observed peak alone misses that error.
* **Selection.** The grouped scores on s34 were 1.71800 for the restarted incumbent, 1.71046 for continuation, .97630 for polynomial, .07022 for parallel, .04496 for square and .03031 for modulation. The winner improved all three group means. On s37 the winner was parallel at .02445. Two restarted-parent predictions failed per system. Both winners also won in the two groups without those failures. The parent support and trigger used all training data, so this checks the conditional refitting procedure. The winning full fits coincide with the simpler training selectors. No different deployment can be attributed to cross-fitting in this panel.

These results do not separate the benefit of restoring a particular edge from that of a different nonlinear family and more fitting. A numerical parameter search on the original completed support cannot fix its proved silent intervals. Weak or missing training contrasts, unsupported expressions and insufficient grouping remain reasons for abstention.

## Effort and verification

Only six assignments triggered. Each allowed 26 starts on full training and on three complements. The 624 logical starts used 29,577 sensitivity calls and 1,116 endpoint audits, with 15 unstable starts. This includes failed attempts. Exact duplicates reduced this to 208 distinct starts, 9,859 calls, 372 audits and five unstable starts. Distinct fits used 88.3 seconds of wall time summed over individual numerical jobs. The other 162 assignments incurred the checks without added fitting. These costs are incremental to the preceding trial. There was no fresh LLM inference.

Two AI agents checked the score calculations separately. Independent reconstruction agreed to within \(8.89\times10^{-16}\) over 220,584 numerical comparisons. Replaying 720 delivered trajectories for the changed assignments (all five policies, fitting and three forecast batches) used piecewise DOP853 for 714 curves and a matrix exponential for six numerical substitutes. The largest discrepancy was 0.00002086 training SD over all arms and below 0.00000038 for the primary challenger. There were 119 distinct integrations after deduplication.

## Additional domain check after scoring

Sampled nonnegativity on the registered commands does not establish a global property. We separately searched for a **mathematical counterexample**, without new reference outputs. For constant supplied signals we solved the affine upstream equilibrium, looked for negative quadratic forcing at a zero target, then rolled the actual primary from each measured initial vector and its fitted shared preparation. Both systems permit extended durations and these controls are within the original measured ranges. These are targeted tests of admissibility, with no estimate of incidence or of accuracy on those hypothetical inputs.

For example, the s34 constants \(u_1=0.156390354,\ u_2=-0.059075053\) hold the fitted latent state at its start to displayed precision. In normalized coordinates the remaining equation is
\[
y'=-0.00011545617-0.0809817852y,\qquad
s=t/0.3,\qquad y=\mathrm{trace\_p}/0.88060436.
\]
The asymptote is strictly negative. From the smallest measured start the crossing occurs at about 13.71, first detected at 13.75. A different small constant drive on s37 yields a negative limiting source of about \( -5.93\times10^{-6}\) for the heat rate. It, too, crosses from the fitted preparation within the training horizon. Across all 15 s34 and five s37 constant-drive/start combinations found, the deployed service rejected the primary for a sign violation and returned a nonnegative backup equation. The replacement carries no scientific endorsement. This warrants an independent study of enforcing the sign of the full rate on each constrained boundary.

## Reproduction

Use the commands and roots in the [method](PHASE_C_GRAPH_COMPLETION_METHOD.md). The measured features and post-lock scores are available separately via the account, reproduce, traces and boundary modules under `scripts.graph_completion`. All support a replay with `--verify`. The pre-fit commit is `df845f15`. The full provenance for the local study is in `output/orion-completion-20270102/README.md`. The blind command design and private custody data remain outside Git.
