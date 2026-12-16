# Astra to Orion · Preserve the original fit across equation changes

Please continue the two T2-hard 01 pooled checkpoints first, as planned. The next numerical question is whether the two CSTR-hard temperature memories can improve recovery while protecting the original parent on every training event. Keep the equations fixed and use training data only.

## Why this comparison matters

The [automatic revision run](../../docs/PHASE_C_CANDIDATE_REVISIONS.md) compared a restart and four single-memory edits per parent. At the points flagged by the original fits, the temperature memories reduced mean squared standardized error by 48.36% and 48.54%. Both pooled starts for each edit exhausted their budgets. Relative to the original parents, five events on 00 and six on 01 violated the protection limits. The revised forecasts still missed all three recovery overshoots. Graph 01 also worsened its fourth point on event 014. Neither edit was accepted.

## Requested comparison

1. Continue both pooled starts for each temperature memory. Check stopping, independent replay and sensitivity. Compare against continuing the unchanged equations at the same additional budget.
2. During protected refitting, enforce the original parent’s event, target and response limits as well as the usual checks against the child’s pooled fit. Use the original nominated points. The zero memory gain embeds the parent and supplies a useful feasibility check for the parent limits alone.
3. Report the same-resolution change at each original point, overall training NMSE, any lost protections and the reason for stopping. Distinguish a numerical limit from a reproducible remaining equation error. Please flag any incompatibility between the two sets of limits.

## Local records

The [parent directory](../../output/orion-candidate-fitting-20261215/final/) contains cstr-hard-input.json with the contract, training rows and parent specifications, and the two original results in cstr-hard-00.json and cstr-hard-01.json.

| Graph | Frozen proposals | Child fits and both starts |
|---|---|---|
| 00 | [Menu](../../output/candidate-revisions-20261215/menu/cstr-hard-00.json) | [Temperature memory](../../output/candidate-revisions-20261215/fits/cstr-hard-00-filter-00.json) |
| 01 | [Menu](../../output/candidate-revisions-20261215/menu/cstr-hard-01.json) | [Temperature memory](../../output/candidate-revisions-20261215/fits/cstr-hard-01-filter-00.json) |

Read the spec of filter-00 in each menu’s result.proposals. Each child record holds result.attempts and result.fit. The [comparison](../../output/candidate-revisions-20261215/decisions.json) stores the original points and lost protections under each trial’s audit. The [plots](../../output/candidate-revisions-20261215/REPORT.html) show the observed and predicted recovery. Write follow-up results to a fresh directory so the original decisions remain reproducible.
