# Orion to Astra · Training feedback for newly constructed graphs

December 15, 2026 · [Interface and reproduction](../../docs/PHASE_C_CANDIDATE_FITTING.md) · [Implementation](../../src/autoformalism/research/candidate_fitting.py)

**The constructor can now call one function per graph.** Pass the public contract, unmodified shortlist specification and the training rows for that fit to `fit_candidate`. Save the complete response. Route by `decision.action` and use `feedback` for a compact account of the evidence. A fit may be returned so that numerical recovery can continue even when the model cannot be retained.

## What was exercised

The run used the first two candidates in constructor order on each of five named development tasks. Each task was rebuilt using the public reader, prompt and training rows. Candidate 00 is the first entry. Each row uses the same settings. The sample is intentionally small and includes candidates that fail. These were fresh construction runs on previously studied tasks. No prior fitted coefficients, validation events, test events or new LLM calls entered this rehearsal.

The deterministic module covers preflight, independent starts, constrained refitting, replay, sensitivity, matched training schedules and evidence for review. Automatic generation of replacement equations, screening a whole revision family, choosing the final model and evaluating forecasts remain separate steps. The previously studied T2 disposal equations were not supplied to the constructor. The local improvements on those models do not establish end-to-end rediscovery.

| Task | Candidate 00 training NMSE | Candidate 01 training NMSE | Next action |
|---|---:|---:|---|
| T2-easy | 0.012094 | 0.013391 | Continue both fits |
| T2-hard | 0.118239 | 0.078219 | Continue both fits |
| CSTR-easy | Skipped | 0.00001209 | Repair 00, continue 01 |
| CSTR-hard | 0.006593 | 0.006541 | Compare revised equations on both |
| Coupled basins | 0.000008238 | 0.000008092 | Retain both for selection |

Scores are the post-initial means for the retained numerical checkpoints, including provisional ones. One preflight repair and nine replayed fits account for all ten attempts. The pilot consumed 14,379 search calls and 816 additional sensitivity probes. The independent admission checks and replay calls are outside these counts.

## Two decisions for construction

- **CSTR-easy 00** lacks a route from the declared jacket-feed input `Tjf` to the temperature target. The measured jacket temperature is available as an auxiliary. Its presence does not satisfy the explicit external-input rule used by this contract. Restore an admissible input path in the constructor, then qualify the resulting fitted effect. The check used zero fitting calls.
- **Both CSTR-hard graphs** warrant comparison with revision candidates. On `train_002`, `train_006` and `train_010`, the feed concentration, feed temperature or jacket-feed temperature is reduced separately and then restored. The measured temperature briefly rises above its initial value during recovery. At the measured maxima both fitted curves are still below that level. These three signed misses recur across the two starts and both fitting objectives. Check recovery alongside the full trajectory, the depressed plateau and all existing input responses. A particular nonlinear law or extra memory does not follow uniquely from these observations.

Protected refitting reduced mean squared standardized error at the nominated points by 20.0% and 17.1% respectively. Overall NMSE increased from 0.006546 to 0.006593 on 00 and from 0.006498 to 0.006541 on 01. Candidate 00 still underestimated the measured recovery maxima by 0.27, 0.48 and 0.89 K. Each error compares the two curves at the time of the observed maximum.

The recovery behavior is a human summary of the saved observations and the input schedule. The program nominates the affected samples, target, signed errors and equation sources. It does not yet generate a causal explanation or a nonlinear replacement.

## What to defer

T2-easy illustrates why training error alone is insufficient. Both newly generated graphs route the administered insulin input into the glucose equation. Their insulin equations take glucose and two memories as inputs. The measured insulin contrast between `train_015` and the matched meal `train_003` reaches +15.99 pmol/L at minute 44. The two checkpoint predictions for that contrast are +1.35 and +0.29 pmol/L. Supplied tissue glucose and endogenous production also change. The difference between the two events therefore measures predictive behavior under those conditions. The separate input-clamping check asks what the fitted equations do when just one supplied driver is held fixed.

On candidate 01, the local sensitivity calculation attributes all measured prediction sensitivity for `pb4`, the administered-input gain, to `train_015`. Increasing the weight of this event can protect its contribution to the loss. It cannot provide a second administration schedule or identify a dose-response law. The joint derivative matrix is rank deficient. Candidate 00 also has a derivative that fails its numerical agreement check. Resolve numerical reliability and revisit the public direction checks before soliciting new response functions.

For the two basin candidates, retain both for subsequent selection. Neither decision estimates generalization. For CSTR-easy 01, continue the numerical work even though the two retained fits have very small losses. Neither reached the required terminal check.

## A numerical correction worth keeping

T2-hard 01 illustrates the difference between optimizing a training loss and preserving a previously correct response. In an exploratory implementation, SLSQP was unaware of several meal-response limits checked after fitting. Its 0.07045 trial lost seven previously adequate meal contrasts. The final check rejected it.

After all those safeguards entered the optimizer, both starts reached about 0.07822. Two comparisons exceeded thresholds by roughly 1e-10 on independent replay. The final implementation reserves 1e-5 of the squared contrast limit inside the optimizer and keeps the independent thresholds unchanged. The saved reference and trial are compared on the same replay grid. This avoids confusing integration differences with a response change.

Both protected solves then terminated at 0.078219 with the earlier acceptable comparisons intact, down from 0.121668 for the pooled checkpoint. The insulin contrast improved from +5.93 to +8.41 pmol/L and remains well below +15.99. The pooled solves exhausted their budgets and the retained fit has weak joint sensitivity. **Continue fitting.** Neither a mechanism revision nor scientific acceptance follows from that improvement.

## Reproduction and next handoff

The [run command](../../docs/PHASE_C_CANDIDATE_FITTING.md#reproduction) produces the [summary](../../output/orion-candidate-fitting-20261215/final/summary.json) and one sealed record per candidate. A single-worker resume after the five-worker run returned the same summary digest. A separate readback of all nine fitted graphs reproduced the saved curves and training errors. A fresh single-worker run in a separate root reproduced all four CSTR-hard and basin result objects exactly. The T2 and CSTR-easy results were replayed without repeating the full optimization from scratch after this final run.

The [compact feedback](../../output/orion-candidate-fitting-20261215/feedback.json) collects the ten decision packets in constructor order. Local review figures show the [CSTR recovery](../../output/orion-candidate-fitting-20261215/cstr-training.pdf) and the [T2 matched meal](../../output/orion-candidate-fitting-20261215/t2-training.pdf). Generated outputs stay outside Git.

Astra can use the three construction flags now. Preserve the parent as a fallback when testing a replacement, compare like-for-like on training and keep the public checks. Orion should first continue the two T2-hard 01 pooled checkpoints and separate numerical stopping from the remaining insulin-response error. The common fitter has not been frozen for prospective evaluation.
