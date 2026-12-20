# Does predicting omitted training commands select a better oscillator?

The two candidates are the [cubic recovery model](PHASE_C_ORION_STABILITY.md) and the [bounded activation model](PHASE_C_ORION_CYCLES.md). Both fit a single signed command and measured output, with causal input memory, shared internal preparation and an oscillatory hidden loop. Their original within-family searches use training error plus response sensitivity to command rescaling and penalties for excessive sustained responses. That risk can prefer a model whose phase extrapolates poorly. Here we compare using this same risk **between** families against predicting groups of previously excluded training commands.

This is a retrospective development comparison. The earlier training-omission results and the [disagreement analysis](PHASE_C_ORION_PRESSURE.md) motivated it. Those results informed the question, so this is not prospective evidence on new systems. The earlier memory revision is outside the candidate set. No official validation, test, private equations or external data are used.

## Scope and design

The caller must establish that a single signed input and output, linear interpolation at command knots, shared hidden preparation and the two feedback families are permissible. The panel applies the existing public input permission and target domain checks. These numerical routines do not determine whether the mechanism specification is true.

Use the existing four whole-event outer complements and one full-training deployment fit per public prompt. Load the exact earlier v3 and v4 outer training fits for these rows, checking method sources, numerical environment, fitting data, optimization stage receipts, and selected stable model. The manifest parses the public training packets and filters by event identifier. It passes only the fitting subset to selection. The outer predictions use singleton requests with a measured initial output and supplied inputs. The outer split can contain a previously seen command with another initial value.

For every fitting subset separately, do the following.

1. Group equivalent input histories together, regardless of measured starts. Express times relative to each event start, scaled by the largest duration. Center the input by the mean initial command and divide by the largest deviation. Remove redundant straight-line knots and round the normalized path on a \(10^{-10}\) grid. Use the lexicographically smaller of the design and its complete sign reversal. If there is exact sign symmetry, keep reflected paths together. Neither response values nor labels set the groups.
2. Keep **all constant-command groups in every inner fit**. Both families require a constant-input witness of sustained oscillation. Holding out the only such command would make both ineligible. Inner prediction therefore measures generalization to varying commands, whereas outer performance includes all events.
3. Order changing schedules by total variation divided by peak absolute excursion from the initial value, normalized mean square excursion, peak excursion, then canonical input geometry. Put members of each consecutive triplet into separate blocks. Assign first to the block with fewest events, breaking ties by aggregate excursion and then block index. Require at least three varying groups. No time or event identifier is built into the design.
4. For each block start both complete numerical procedures from scratch on its complement. Recompute normalization, matching initial-condition evidence, starts, coefficients, latent preparation and numerical qualification on that subset. Keep all optimizer failures and evaluation caps. The cubic family has eight starts with up to 955 evaluations each, the bounded family twelve with up to 800 each. Both can add three refinements of up to 320 evaluations each. No parameter is imported from an older experiment, another inner fit or the outer fit.
5. The numerical input to an inner fit is serialized by role and sorted by its own times, inputs and targets, preserving every sample. Identical problems under different public channel labels share one calculation only after exact record comparison. A digest mismatch requires a distinct fit. The public prompts and original outer model seals remain separate. This is computational deduplication, not independent replication.
6. Freeze inner predictions before computing their errors. For a changing input group \(g\) held in block \(b\) and family \(f\), use
   \[
   L_{fg}=\frac1{|g|}\sum_{i\in g}\frac{1}{(n_i-1)s_{-b}^2}
   \sum_{j=1}^{n_i-1}(\hat y_{f,-b,i,j}-y_{i,j})^2,
   \qquad L_f=\frac1{G}\sum_gL_{fg}.
   \]
   Index zero supplies the exact initial measurement. The variance is the population variance of all target samples in that inner fitting subset. Give all distinct held groups equal weight.
7. For the nested choice require a qualified full outer refit and a finite forecast for every held inner command. Choose the smaller \(L_f\). Resolve exact ties with lower outer training risk and then v3. Abstain if neither qualifies. The separate risk comparator chooses the smaller outer training criterion among qualified outer fits, breaking exact ties with v3. The two other comparators always use the corresponding original family. Deploy one choice per outer fitting subset. Never mix models by request.
8. Freeze all choices before issuing outer forecasts. Freeze all outer forecasts before scoring. Use mean post-initial squared error normalized by the outer fitting population variance, averaged equally across omitted events. Report coverage and withhold an overall mean for an incomplete arm. Compare paired gains, median and worst case. A separate diagnostic removes one group score at a time and repeats the arithmetic ranking without refitting or changing any decision. These are influence checks on the ranking, not independent confidence estimates.

## Standalone use

```python
from pathlib import Path
from autoformalism.research.integrated_forecast import inputs
from scripts.graph_release.release import packet
from scripts.orion_nested import fit, predict

prompt, rows = packet(Path(public_folder))
bundle = fit(rows, checkpoint=Path(new_checkpoint))
response = predict(bundle, inputs(request_row))
```

The default runs all inner and outer fits in the checkpoint directory. To reuse only unchanged outer fits, pass `outer={"v3": old_v3_fit_directory, "v4": old_v4_fit_directory}`. The bundle retains the model alternatives, chosen family per policy, fitted risks, group errors, and deletion checks. A request cannot contain future targets. Missing eligible choices raise an explicit error. An outer model is retained intact, including its convergence flag, fitted equations and restrictions.

## Panel reproduction

Use the same Python and package versions as the archived original fits. Set `P1` and `P2` to the two public prompt directories. Set `V3` and `V4` to the respective original study panel roots. From the checkout run

```bash
export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1
D=output/orion-nested-20261220
python -m scripts.orion_nested.scratch --root "$D/cold" --workers 2 "$P1" "$P2"
for phase in inner select freeze score
do
  python -m scripts.orion_nested "$phase" --root "$D/panel" \
    --cold "$D/cold" --v3 "$V3" --v4 "$V4" "$P1" "$P2" || exit 1
done
```

Each stage revalidates the earlier receipts. Partial optimization retains the original start and stage checkpoints. A missing earlier stage blocks downstream use. Repeat the same command to resume. Use a new directory if the numerical environment, code or training data differ.

## Decision and coverage

**Keep v4 as the stronger fixed candidate in this comparison.** Nested prediction lowered the mean error of the earlier training-risk choice by 40.5% and corrected its costliest selection error. It remained 4.8% worse than deploying v4 on every fold. With the complete fitting set both selectors chose v4. The nested procedure is a promising comparison against training risk and adds considerable compute. This panel alone does not justify making it mandatory.

Both public variants issued all forecasts, and their inner rankings, decisions and outer scores were equal. They contain the same numerical data under channel renaming. Treat these as 16 distinct training omissions. Thirteen involved a command not seen in that outer fitting subset. The three repeated constant commands had different starts.

| Policy | Covered per variant | Mean NMSE | Median | Worst |
| --- | ---: | ---: | ---: | ---: |
| Fixed v3 | 16/16 | 0.71584 | 0.15975 | 3.67413 |
| Fixed v4 | 16/16 | **0.39611** | **0.12575** | **2.55109** |
| Lower training risk | 16/16 | 0.69783 | 0.15516 | 3.67413 |
| Nested selection | 16/16 | 0.41517 | 0.13897 | **2.55109** |

Each pair in the next table lists v3 first and v4 second. The risk column combines training error with response stress checks. The inner and outer columns are prediction errors. Only the first two enter the respective decisions.

| Fitting subset | Changing groups / anchors | Risk v3 / v4 | Inner v3 / v4 | Risk choice | Nested choice | Outer v3 / v4 | Single-group flips |
| --- | ---: | ---: | ---: | --- | --- | ---: | ---: |
| Fold 0 | 10 / 2 | 0.0820 / 0.0503 | 1.2122 / 0.7987 | v4 | v4 | 0.2229 / 0.2889 | 1/10 |
| Fold 1 | 9 / 3 | 0.0181 / 0.0423 | 0.4445 / 0.1948 | v3 | v4 | 2.1673 / 0.9604 | 0/9 |
| Fold 2 | 9 / 3 | 0.1100 / 0.0744 | 1.3461 / 0.6711 | v4 | v4 | 0.2888 / 0.2269 | 0/9 |
| Fold 3 | 11 / 1 | 0.1122 / 0.0991 | 0.7533 / 0.9818 | v4 | v3 | 0.1844 / 0.1081 | 0/11 |
| Complete | 13 / 3 | 0.1067 / 0.0623 | 0.7768 / 0.4889 | v4 | v4 | — | 0/13 |

Relative to training risk, nesting improved four events, worsened four and tied eight. The main gain came from avoiding the v3 error on the long command in `train_005`, reducing its error from 3.6741 to 0.0839. The short pulse in `train_002` worsened from 2.4592 to 2.5511. In fold 3 the selector correctly preferred v3 on two of three inner blocks, but the preference did not transfer to the outer average. It improved one event relative to v4 and worsened three. For example, error rose from 0.1439 to 0.4396 on `train_010`. In total, nesting beat v4 once, lost three times and tied twelve.

The choice on fold 0 changed when the inner loss of `train_005` was removed. No single group removal changed the other four choices. The unfavorable choice in fold 3 was also robust to this deletion check. This is why a stable ranking cannot be interpreted as a guarantee of extrapolation quality. Inner and outer training sets differ in size and in which drives they contain. Their optimization endpoints may differ, too. No outcome was used to choose a new rule.

## Checks and costs

The 30 comparisons implied by five fits per variant and three inner blocks reduced to 15 distinct numerical pairs. Each pair used 8–12 fitting records. All 30 fresh model fits qualified for numerical replay. The stored optimizer convergence flag was true for 14/15 v3 fits and 6/15 v4 fits. A finite forecast alone is insufficient evidence of numerical convergence. The fresh searches took 71,839 v3 and 105,852 v4 optimizer evaluations, jointly 177,691 in 62 minutes 52 seconds elapsed with two workers. This excludes the earlier outer fits. Independent verification rechecked all 104 distinct inner forecasts, 64 earlier outer model forecasts across both variants, group isolation, variances, choices, and outer means, medians and maxima. Resuming with one worker reproduced the same cold receipt and all subsequent digests.

| Receipt | SHA-256 |
| --- | --- |
| Initial protocol | `5cca635c512d4ed216e9f64bb7167d44397c9eca71df855b88d2fe3c59a76777` |
| Cold optimizer panel | `cebb1b661659d8be0bccc081520b49364a5d9c11c0532b45bc2a6627f67223f2` |
| Inner predictions | `ffd794b554a179bf6a3b041e4f51be626ec2c8d26d0ee5e529c9c732b19d6962` |
| Decisions | `3c59533aec3030a002387716394cd43d91a0ddc5295ba7c503f41816fe34bb5e` |
| Outer predictions | `47f69f8989bf401d64a63d7a3bf830ed294168e0880b91bbc45bbcab30c7f9c4` |
| Scores | `017d475846f534ef9129e734d58c317caa2723e39036d7d9dae3718070634a9c` |

Local files in `output/orion-nested-20261220/` include the initial protocol and source hashes, split assignments, training receipts, decision ledger, original and resumed execution logs, numerical audit and `selection.pdf`.
