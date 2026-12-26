# Which three observation equations would earn the fitting budget?

26 December 2026 · [Plan](PHASE_C_BALANCE_SCREEN_PLAN.md) · [Rankings sealed before the comparison](PHASE_C_BALANCE_SCREEN_RANKS.md) · [Orion’s full coverage study](PHASE_C_READOUT_COVERAGE.md)

**Removing the quota of one nomination per output transformation would have found the lowest observed training NMSE in three slots.** Separating intervals with constant and changing inputs also improved on the original shortlist, but less. These are training results from the one qualifying source–target pair among nine systems. We have no evidence of a validation advantage for the new shortlist. The [registered forecasts](PHASE_C_PROCESS_EVIDENCE_RESULTS.md) are unchanged.

## Comparison

The existing screen supplied 72 distinct equations for the same chemotaxis observations. The joint check reproduced their original ordering, both starting vectors per equation, the previously nominated subset and all nine training packet identities. A slot covers two starts of one structure. Each attempted fit can spend up to 108 sensitivity evaluations. Failures consume their slots. We separately compare fitting a free equilibrium and requiring exact equilibrium at the level of the stationary control. No new mathematical functions or fitted warm starts enter this comparison.

| Strategy | Original positions | Best free NMSE | Eligible starts | Best fixed NMSE | Eligible starts |
|---|---|---:|---:|---:|---:|
| One nominee per output transformation | 1, 2, 3 | 0.04793036 | 4/6 | 0.06244195 | 4/6 |
| Same pooled score, no quota | 1, 4, 5 | **0.04726587** | 6/6 | **0.06193606** | 6/6 |
| Separate increments, no quota | 1, 7, 10 | 0.04764443 | 6/6 | 0.06229877 | 6/6 |
| All returned equations | 1–72 | 0.04726587 | 81/144 | 0.06193606 | 85/144 |

A single coverage run supplies these overlapping subsets. There were **288** attempts in total. The full comparison used 4,465 free and 4,679 fixed sensitivity evaluations. The three shortlists used respectively 194, 93 and 57 free evaluations, and 184, 90 and 58 fixed evaluations. These numbers exclude screening and audit integrations. Each screening method evaluated 1,600 grid settings. Removing the quota reuses the original screening work.

### Why the screen mattered

The first equation in the original list already uses log odds of the output. Slots two and three were reserved for log and identity outputs. Their best free training errors were 0.29719 and 0.48887. They displaced other log-odds candidates. The strongest observed form, position five, changes the effect of a nonnegative input from

\[
 g_1(u)=\log(1+u/w)
 \quad\text{to}\quad
 g_5(u)=\log(1+u/w)-\log(1+u/(w+d)),\qquad w,d>0.
\]

The second transformation has the finite high-input limit \(\log(1+d/w)\). It reduced the best observed training error by only 1.39% free and 0.81% fixed, while adding a coefficient. The linear feedback and its mixed extension were effectively tied. An extra cubic term was negligible. No causal interpretation of that coefficient follows.

The alternative screen fits feedback on unchanged inputs and input gains on changing inputs. Its score is the larger relative error of those blocks. Ten equations, including the best fitted form, tied at 0.0671267 on the first block. The deterministic complexity tie rule therefore affected which three went forward.

| Original position | Output transform | Input transform | Feedback | Error on unchanged inputs | Error on changing inputs | Best free NMSE | Best fixed NMSE |
|---:|---|---|---|---:|---:|---:|---:|
| 1 | Log odds | Log | Linear | .06713 | .06608 | .047930 | .062442 |
| 2 | Log | Difference of logs | Linear | .40547 | .27775 | .297187 | .313407 |
| 3 | Identity | Tanh | Linear | .56270 | .27786 | .488867 | .546132 |
| 4 | Log odds | Log | Linear and cubic | .06713 | .06608 | .047930 | .062442 |
| 5 | Log odds | Difference of logs | Linear | .06713 | .05226 | .047266 | .061936 |
| 7 | Log odds | Asinh | Linear | .06713 | .03574 | .048968 | .063807 |
| 10 | Log odds | Saturating ratio | Linear | .06713 | .00841 | .047644 | .062299 |

The smallest incremental error on changing intervals among these nominees would also have missed the winner. It approximates integrated equations at the measurements, whereas forecasts must evolve under their own predictions.

### Does the broader search explain imperfect recovery?

All six shortlist winners passed both recovery checks on all 12 supported training changes, and the automatic assessment of the complete specification remained unresolved. For the best free equation, the attracting level was 0.344954 against the measured start of 0.326813. This discrepancy is 0.127 training standard deviations, slightly larger than for the original equation. Requiring zero drift raises the best observed training error even after going from three to 72 equations. The limited shortlist explains only a small part of the discrepancy. This finite set and two local starts per form cannot prove a family-wide impossibility.

**Decision.** Retain the original forecasts and report the quota as a design choice. If a future study compares search strategies, the simple pooled ranking is a useful control. One qualifying task is insufficient evidence for a general change in policy.

## Reproduce the join

Use the existing [rankings](PHASE_C_BALANCE_SCREEN_RANKS.md) and the [independent coverage receipts](PHASE_C_READOUT_COVERAGE.md). The command has no forecast or validation input.

```bash
export PYTHONPATH="$PWD/src:$PWD"
sd=output/process-evidence-20261226
.venv/bin/python -m scripts.process_evidence.screen_review "$sd/ranking" 52a57d7b462870e2bdb3e5af421ee065ff7bb565e90cddda7d0642cefee5e74e output/orion-readout-coverage-20261226 c72525d82d0c255ab5de5460feec4d21169e9b0058c9406e5ad65801029dfcc7
```

The output `ranking/comparison.json` has identifier `646a139cd2640a49f09db936f79056cfb1ef7ffe0fff6b3af742de6aed8e2b3e`. It records all ranks, errors, eligible and failed trials, recovery counts and nominated equations, including tasks with no original slots.
