# One automatic revision after candidate fitting

**December 16 update.** Orion now owns revision and fitting. Astra owns interpretation and initial construction. The [shared decay-rate rule](PHASE_C_DECAY_REVISIONS.md) can trigger one separate timing trial after replay, including for a parent with `continue_fit`. The result appears under `timing_review` in the candidate decision. The original selection stays in place pending scientific review. The December 15 results below describe the earlier protocol.

This training-only rehearsal uses all ten records of the [December 15 intake](PHASE_C_CANDIDATE_FITTING.md). Neither a benchmark name nor a hand-selected event enters the revision rule. The model families, thresholds and budget are design choices. The source intake uses deterministic public readers. The separate 20B role interpreter is still under evaluation.

For eligible two-output systems the runtime also checks whether the specified delayed pathway can carry the effect after removing a parallel input to the stock. See [indirect-route results and safeguards](PHASE_C_INDIRECT_ROUTE.md). The comparison is advisory and lives under `timing_review.indirect`.

## Decision rule

1. Use Orion's action. Keep retained fits for later selection. Leave numerical recovery and unresolved cases with the fitter or reviewer. Never silently accept an unresolved parent.
2. For one absent required input, simulate the constructor's starting equations without optimizing. If the target already responds through supplied histories, use the existing [measured intermediate search](PHASE_C_INPUT_ROUTES.md) to replace an auxiliary with a generated state. Advance the simplest passing alternative, breaking ties by target NMSE and ID. Otherwise try the existing direct, delayed and combined edits when matched schedules justify them. A repaired graph needs a retain decision, a resolved effect on the nominated target, adequate matched responses and, for an intermediate, the independent auxiliary checks after fitting.
3. For stable, recurring equation errors, save every point and compare a restart of the same equations against one added memory per alternative. For each affected differential target, consider each external input and that target's own simulated value. Rank by the number of affected events where the signal changed by the time of the observed error. Break ties by target and driver names. Keep up to four. Use a common training median of initial readings as the center. A filter starts at zero and approaches the centered signal at a positive fitted rate. Its signed gain starts at zero so the original equations remain available. Skip storage balances needing a coupled edit.
4. Apply the identical fitting procedure, budgets and seed to all trials. Recheck original and revised forecasts at matched resolution. Require a retain decision, all of Orion's protections relative to the original fit, a reduction of at least 10% in mean squared standardized error at the original points and no original point still outside its recorded error floor. Report improvement separately from full success. Prefer a passing restart to added complexity. Among equal-size passing alternatives prefer lower training NMSE, then identifier. If none qualifies, keep the original record and its unresolved status.

The 10% threshold follows the existing protected-refit rule. The filter cap is a budget choice. These tests do not guarantee generalization, causal attribution or that the family contains an adequate model.

## December 15 training results

The first two candidates per task came from Orion’s saved intake. Rebuilding all five shortlists from the public prompts and training rows reproduced their input digests. The revision run reused the ten parent records. It made no LLM calls and accessed no validation or test events.

| Graphs | Action taken | Outcome |
|---|---|---|
| Coupled basin 00 and 01 | Retain | Both available for later selection |
| T2-easy 00 and 01, T2-hard 00 and 01, CSTR-easy 01 | Continue fitting | All five deferred until numerical recovery |
| CSTR-easy 00 | Restore one required input path | Repaired graph retained |
| CSTR-hard 00 and 01 | Compare two restarts and eight edits | Both originals remain under review |

The 11 additional trials used 16,862 search evaluations and 814 sensitivity probes. Replays and independent checks are additional. Each start had the same maximum of 1,000 pooled and 500 protected evaluations. Candidate generation, fitting and review have separate checkpoints. See the local [plots](../output/candidate-revisions-20261215/REPORT.html) and [decisions](../output/candidate-revisions-20261215/decisions.json).

### A missing input path

CSTR-easy 00 consumed measured jacket temperature while omitting the required jacket-feed input. The fitter declined the original graph before optimization. Two of six ways to generate an intermediate passed the screen. The simpler one advanced. With rounded coefficients, the fit gives

$$
\begin{aligned}
\dot J &= 1.49857(T_{jf}-J)+1.49918(T-J), & J(0)&=T_j(0),\\
\dot Z &= 80.2013(C_f-C)+1.00251(T_f-T)+2.50681(J-T), & Z(0)&=T(0)+80.0290\,C(0),\\
T &= Z-80.0290\,C.
\end{aligned}
$$

The model still uses the supplied concentration history $C$. It generates jacket temperature $J$ from its initial value, jacket-feed temperature $T_{jf}$ and reactor temperature $T$. Replacing the measured jacket history after time zero with its initial value left all 16 reactor forecasts unchanged. Holding the jacket-feed input fixed changed the predicted reactor temperature by as much as 6.67 K. The reactor and jacket training NMSEs were $5.41\times10^{-8}$ and $6.51\times10^{-7}$. Both responses passed all ten matched comparisons.

### A recurring recovery error

For each CSTR-hard parent the algorithm tried one memory of each of three external inputs and one of simulated temperature. For driver $d$, it added $gM$ to the affected derivative with

$$
\dot M=e^\ell(d-\mathrm{median}_j\,d_j(0)-M), \qquad M(0)=0.
$$

The fitted temperature memories showed the largest reductions at the originally flagged points. The percentages below measure mean squared standardized error at those points only.

| Parent | Original points | Reduction | Overall training NMSE, original → edit | Events exceeding parent limits |
|---|---:|---:|---:|---:|
| 00 | 3 | 48.36% | 0.006593 → 0.006548 | 5 |
| 01 | 4 | 48.54% | 0.006541 → 0.006482 | 6 |

During recovery on events 002, 006 and 010, the observed temperature briefly exceeded its initial level. Both edits still predicted a temperature below that level at each observed maximum. Graph 01 also missed an early point on event 014 by 0.293 K, up from 0.243 K. Neither edit reached a reliable pooled stop. The current fit protects the child’s pooled reference internally. Independent replay against the original parent exposed the event regressions. The [numerical follow-up](../work/agent-comms/2026-12-15-candidate-revisions-for-orion.md) asks whether including those original limits during fitting changes this result.

## Reproduction

Use the [current reproduction procedure](PHASE_C_DECAY_REVISIONS.md#reproduction) for a fresh run. The historical commands below require the saved December 15 intake, matching numerical environment, fitter sources from 74c57f4 and revision scripts from f7e47c20. The archive steps isolate both without changing the checkout.

~~~bash
parent=output/orion-candidate-fitting-20261215/final
r=output/candidate-revisions-20261215
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -p "$r/reference"
git archive 74c57f4 src/autoformalism | tar -x -C "$r/reference"
git archive f7e47c20 scripts | tar -x -C "$r/reference"
export PYTHONPATH="$PWD/$r/reference/src:$PWD/$r/reference"

.venv/bin/python -P -m scripts.run_candidate_revisions --source "$parent" --root "$r" --workers 4
.venv/bin/python -P -m scripts.score_candidate_revisions --source "$parent" --root "$r"
~~~

Repeating the run with one worker reused the sealed fits and reproduced the decisions. Use new parent and revision directories for changed inputs or software. Generated results stay outside Git.
