# What the runtime could tell before the first fit

[Audit plan](PHASE_C_ROBUST_TRANSFER_INTAKE.md) · [History proof and scope](PHASE_C_ROBUST_TRANSFER_DIAGNOSTICS.md) · [Audit CLI](../scripts/robust_transfer/intake.py) · [Earlier winning graphs](PHASE_C_ROBUST_TRANSFER_RETROSPECTIVE.md)

**Use a positive history floor to guide graph repair.** In the two earlier
synthetic panels, 2,810 of 10,944 charged hybrid starts had unavoidable
training error from an inaccessible history. The floor alone exceeded
an earlier numerically qualified fit in 158 slots. It exceeded an earlier
fit with mathematical support in 68. Thus a conflict can often be seen
before fitting, while deciding to skip a fit on accuracy grounds requires
much stronger evidence.

## Training-only retrospective audit

A job is one system and one run. There are 48 jobs per panel for the
algorithm alone and 144 per panel with three repetitions of the hybrid
constructor. Starts include failures and duplicates. A numerical request
is counted once per job for the work columns, even if pitched twice.
Here every initial nominee was a typed ODE. All 10,428 qualified losses
across the two types of run respected the corresponding lower bound at
the declared numerical tolerance. This check uses the **initial queue**,
a different denominator from the 15 library winners in the earlier review.

| Constructor and panel | Charged | Distinct | Qualified | Positive floor | Above 0.10 | Earlier eligible fit exists | Above that best fit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Algorithm 1 | 1,840 | 1,840 | 1,379 | 520 | 116 | 1,772 | 28 |
| Algorithm 2 | 1,800 | 1,800 | 1,346 | 430 | 120 | 1,744 | 20 |
| Hybrid 1 | 5,532 | 5,224 | 3,938 | 1,562 | 352 | 5,183 | 98 |
| Hybrid 2 | 5,412 | 5,106 | 3,765 | 1,248 | 322 | 5,054 | 60 |

| Constructor and panel | Above best fit, distinct | Their calls / all calls | Earlier supported fit exists | Above best supported fit | Distinct above supported | Calls above supported |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Algorithm 1 | 28 | 1,929 / 126,692 | 1,494 | 18 | 18 | 1,209 |
| Algorithm 2 | 20 | 1,529 / 128,873 | 1,260 | 0 | 0 | 0 |
| Hybrid 1 | 92 | 5,757 / 336,146 | 4,667 | 68 | 64 | 3,813 |
| Hybrid 2 | 60 | 4,497 / 339,594 | 4,015 | 0 | 0 | 0 |

In the hybrid queues the first occurrences above an earlier fit accounted
for 10,254 of 675,740 objective calls (1.52%). Only 13 of 288 jobs had such
a slot. These are recorded charges under the original ordering. Time per
call varies. Job-local caching does not measure computation shared between
studies. Rejecting a structurally constrained fit can also remove a useful
scientific alternative, a compact candidate or a start for a later edit.

A floor below the incumbent does not tell us whether its optimizer will
reach the incumbent. Conversely, even when it exceeds the incumbent there
can be an argument for retaining the proposal under other goals. The
comparison across slots makes no claim about independent samples, elapsed
time savings or future prediction. No slot, model or language request was
changed by this audit.

## Reproduction

Use the paths and protected training digests for the two earlier panels
in the [replay notes](PHASE_C_ROBUST_TRANSFER_RETROSPECTIVE.md). Use
separate fresh `DEST` directories. The second command visits jobs in the
opposite order but always compares to previous slots in nominal forward
order. It must reproduce every receipt.

```bash
"$PY" -m scripts.robust_transfer.intake "$P" "$R" "$X" "$DEST" "$PROTECTED_PIN"
"$PY" -m scripts.robust_transfer.intake "$P" "$R" "$X" "$DEST" "$PROTECTED_PIN" --verify
```

The per-job `projection.json` records the targets and floors before
joining fitting costs. The per-job `comparison.json` records the earlier
losses, eligibility and first-occurrence flags. The two verified
`summary.json` artifact digests are

```text
panel 1  992dec84c9852e166398dc5667583a75a5dfce35d6c37b356aaa55b1f3cbf6cf
panel 2  c01bb1cc77f9c3841cfb9daadc29923f0fdfac0dc7c63b4bb0ee6dc5255ae144
```
