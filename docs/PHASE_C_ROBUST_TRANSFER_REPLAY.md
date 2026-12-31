# Replaying forecast protection and graph simplification

[Results](PHASE_C_ROBUST_TRANSFER_RESULTS.md) · [Registration](PHASE_C_ROBUST_TRANSFER_PLAN.md) · [Public discovery contract](PHASE_C_DISCOVERY_INTERFACE.md) · [Earlier language search](PHASE_C_PROTECTED_FUNCTIONS_REPLAY.md)

## Applying one policy on a new public problem

The standalone command uses exactly the **combined** branch. It executes
up to three further nonlinear starts. It never fits the polishing and
direct controls to decide whether to use the compact graph. The initial
language proposals and an eligible post-fit function request remain
available through the preceding pipeline. Both graph editing and the
choice of numerical backup are deterministic. No model call is made
by this continuation.

Use the [one-problem instructions](PHASE_C_PROTECTED_FUNCTIONS_REPLAY.md#one-public-problem)
through graph construction and the completed deterministic library.
Set the environment as there, including single-threaded numerical
libraries. For the subsequent language search, use `--mode routed`
and a new output directory. The source packet must have 1–2 measured
targets, dense clean observations, shared preparation, piecewise-linear
inputs and a cited reading accepted by the public constructor. A curve
with measurement noise cannot justify the exact history test.

```bash
X="$WORK/routed"
Y="$WORK/combined"
"$PY" -m scripts.protected_functions.single continue \
  "$PACKET" "$READING" "$B" "$L" "$LIBRARY_PIN" "$X" --mode routed
```

If the command returns `awaiting_responses`, obtain the cached answer
as in the earlier procedure and repeat the same command with
`--reply "$RESPONSES" "$REPLY_PIN"`. Save the final `artifact_sha256`
as `ROUTED_PIN`. The new command checks the preceding model and the
history of saved decisions before computing any further fit.

```bash
"$PY" -m scripts.robust_transfer.single continue \
  "$PACKET" "$READING" "$B" "$L" "$X" "$ROUTED_PIN" "$Y"
"$PY" -m scripts.robust_transfer.single continue \
  "$PACKET" "$READING" "$B" "$L" "$X" "$ROUTED_PIN" "$Y" --verify
```

Save the returned `model` digest as `DEPLOY_PIN`. External pins matter
because a changed payload and a recomputed self-hash cannot establish
continuity. The files in `Y` include the normalized equations, original
role spellings, gain vector, scale factors, receiver, removed processes,
screened alternatives, reasons for every rejection and the exact order
of permissible backups. Keep these separate from the forecast inputs.

To see whether a primary still misses an input effect, use a fresh
`CHECK` folder outside the source and deployment folders and run the
[training check](PHASE_C_ROBUST_TRANSFER_PATHWAYS.md). This reports a
remaining discrepancy separately from the public requirement grade.
It makes no selection or fitting decision.

```bash
"$PY" -m scripts.robust_transfer.pathways model "$PACKET" "$Y" "$DEPLOY_PIN" "$CHECK"
```

A forecast needs only the public packet, the deployment and its
independently saved digest, and an outcome-free schedule file.

```bash
"$PY" -m scripts.robust_transfer.single forecast \
  "$PACKET" "$Y" "$DEPLOY_PIN" "$SCHEDULES" "$OUT"
"$PY" -m scripts.robust_transfer.single forecast \
  "$PACKET" "$Y" "$DEPLOY_PIN" "$SCHEDULES" "$OUT" --verify
```

Use an outcome-free JSON request containing `packet` and `batch`, with
one `slot` and `schedule` per request. A schedule has only the measured
start, grid, external inputs, auxiliaries and fixed covariates. All
targets of an event come from one source. Inspect `responses` and the
corresponding `rejected` entries in `OUT/forecasts.json`. A served ID
different from the selected ID always loses support. The numeric
filter and the constant trajectory make no mechanism assertion.

## Replaying a comparison

Use distinct directories for each panel. Preserve the registered
runtime and strictly separate schedules from answers. Set shell variables
using independently saved digests. No request needs a network call
during replay with a complete response journal.

| Variable | Contents |
| --- | --- |
| `P` | Public panel, then the schedule release, then the answer release |
| `R` | Original scratch comparison training folder |
| `X` | Protected function comparison training folder |
| `Y` | New work directory for this experiment only |
| `W` | One to six workers, subject to the shared total limit |
| `PROTECTED_PIN` | Verified training artifact ID from the protected comparison |
| `EARLIER_EVIDENCE` | Corresponding training audit artifact ID |

Follow the [protected replay](PHASE_C_PROTECTED_FUNCTIONS_REPLAY.md#replaying-a-comparison)
through its training audit **only**. At this point the new panel has
no issued forecasts. A historical replay can reuse its earlier verified
training folders and submission. Never transfer starts across panels.
Use the experiment's original static graph policy in both cases.

```bash
"$PY" -m scripts.robust_transfer.study "$P" "$R" "$X" "$Y" \
  "$PROTECTED_PIN" --workers "$W"
"$PY" -m scripts.robust_transfer.study "$P" "$R" "$X" "$Y" \
  "$PROTECTED_PIN" --workers "$W" --verify
```

The initial command produces only a draft. The verification command
revisits jobs in the opposite order, checks fit receipts, replays both
successful and failed numerical endpoints and recomputes the choices.
Set `TRAINING` to its `training` digest. Send the independent custodian
this digest and the raw SHA-256 of `Y/training/lock.json`. The training
audit can run before any schedule is available.

```bash
"$PY" -m scripts.robust_transfer.evidence "$P" "$R" "$X" "$Y" \
  "$TRAINING" "$EARLIER_EVIDENCE"
```

Save `evidence` as `EVIDENCE`. Once the committed inputs are released,
run both issuance commands. On the two historical panels **only**, add
`--previous-issue "$PREVIOUS_SHA"` to both, supplying the raw hash of
the pre-existing 29-label lock. That forces a read-only comparison
with all earlier forecast files. For the new panel, the original
comparators are generated by their own issuer and included verbatim.

```bash
"$PY" -m scripts.robust_transfer.issue "$P" "$R" "$X" "$Y" \
  "$TRAINING" --workers "$W"
"$PY" -m scripts.robust_transfer.issue "$P" "$R" "$X" "$Y" \
  "$TRAINING" --workers "$W" --verify
```

The second pass reorders events and checks the full 50-label roster.
Transmit only the final `Y/issued/lock.json` and its 2,400 cited
forecast files with the externally recorded `lock_sha256` (`ISSUED`).
Keep the rejected attempt evidence in `Y/service` and its index in
`Y/issued/submission.json`. After the independent reference release,
supply its file and raw digest to the offline scorer.

```bash
"$PY" -m scripts.robust_transfer.recount "$P" "$Y" "$EVIDENCE" \
  "$ISSUED" "$P/reference.json" "$REFERENCE_SHA"
```

`Y/analysis/recount.json` contains all events, paired effects, support
and service status, system averages, contrasts and family uncertainty
summaries. The scorer refuses the complete-panel estimate if any
forecast is missing. A returned persistence forecast is included.
No service answers, datasets, numerical caches or submitted forecasts
are stored in version control.
