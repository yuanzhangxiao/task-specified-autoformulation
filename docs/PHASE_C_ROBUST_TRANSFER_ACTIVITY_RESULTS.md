# When a good numerical fit contains a nearly inactive state

31 December 2026 · explanatory check of rejected training points

[Fixed protocol](PHASE_C_ROBUST_TRANSFER_ACTIVITY.md) · [Implementation](../scripts/robust_transfer/activity.py) · [Earlier comparison](PHASE_C_PROTECTED_FUNCTIONS_RESULTS.md)

**The existing veto was meaningful. A smaller version of the rejected graph could pass it.**
Two systems had a legal simplification of this kind. Neither required
moving the surviving coefficients to clear the checks. This check did
not issue a forecast, amend an earlier decision or spend any of the new
blind comparison's slots.

| Audit level | Earlier scratch panel | Earlier protected panel |
| --- | ---: | ---: |
| System by repetition records | 144 | 144 |
| Included a routed graph search | 35 | 23 |
| Original graph attempts | 105 | 69 |
| No qualifying endpoint | 9 | 9 |
| Best replayable endpoint failed only latent activity | 9 | 6 |
| Proposed individual latent deletions | 9 | 6 |
| Blocked because the deletion removes the nominated process | 3 | 3 |
| Remaining legal deletions | 6 | 3 |
| Passed with surviving parameters fixed | 6 | 3 |
| Passed after one independently bounded fit | 6 | 3 |
| Repetitions with any successful deletion | 3 | 3 |
| Distinct systems with any successful deletion | 1 | 1 |
| Additional objective calls / endpoint audits | 60 / 12 | 6 / 6 |

The repetitions gave the same endpoints in these examples. Six accepted
deletions on the first panel come from two attempts, each repeated three
times. They provide evidence on only one system.

| System and attempt | Routed incumbent | Rejected endpoint | Delete only | Delete and refit | Increase if new link then zeroed¹ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Scratch s24, graph-0 | 0.115530 | 0.00692209 | 0.00693479 | 0.00693438 | 0.120661 |
| Scratch s24, graph-1 | 0.115530 | 0.00739818 | 0.00740646 | 0.00740567 | 0.120991 |
| Protected s23, graph-0 | 0.141615 | 1.804e−16 | 1.804e−16 | 1.804e−16 | 0.150496 |

¹ All entries are training NMSE or absolute changes in training NMSE.
The last column keeps the surviving parameters fixed at the delete-only
checkpoint. A zeroed link can test local contribution in that particular
realization. Another graph or a compensating refit could replace it.

## Interpretation

On scratch s24, the added input entered the first measured rate.
Through reciprocal coupling this can help both measured outputs. The
larger inaccessible-history error belonged to the second output. That
identifies a consequence of missing information, without locating a
unique direct receiving rate. Deleting the second hidden state left
one hidden state and ten processes. Its old contribution was almost
constant but nonzero. Deletion changed the loss slightly. It was not
an algebraic identity or a proof that the state is absent physically.

On protected s23, a three-process model with no hidden state was
sufficient on the training grid. Its public path claims allowed this
representation. We retained the activity rule on all surviving
coordinates. On that system's other proposal and on scratch s20,
removing the state would also erase the nominated link. All six of
these deletions were declined.

Do not infer the rate of successful simplification in general from
these two systems. The study conditions on earlier numerical failures.
The registered primary comparison uses the new search's own starting
point for reductions. It cannot retroactively select an archived
failed point because this diagnostic succeeded.

## Reproduction

Use the single-threaded setup and earlier panel directories described
in [the replay guide](PHASE_C_ROBUST_TRANSFER_REPLAY.md). The following
uses only the three fitting directories in each row. Use a different
empty output root `D` for each.

```bash
"$PY" -m scripts.robust_transfer.activity "$P" "$R" "$X" "$D" "$PROTECTED_PIN"
"$PY" -m scripts.robust_transfer.activity "$P" "$R" "$X" "$D" "$PROTECTED_PIN" --verify
```

| Panel | Earlier training artifact | Verified summary artifact |
| --- | --- | --- |
| Scratch | `41b1843829bd57778c41c6fe1c4dd0481e8bab60f54ead28443a26d626a47e77` | `ef19046a393c161b1c399d3d2a3b6ebbf818f2e044155efdee3bdf6d106c7fa1` |
| Protected | `be2fe049e2e23226431dd16277ebdd81497284af19ebc1686c9947268047918a` | `cce6d140da4b384557c37b23062aaf2f899ac53c0560c9b5661b108c31d43eff` |

Both reverse-order verifications reproduced the complete summaries.
The initial diagnostic reader could not construct the *removal replay*
when the final hidden state was deleted. It raised an exception before
the affected comparison. The diagnostic now uses the same observed-only
operator as the registered continuation for that replay. A regression
test compares both readers on their common domain. We reran this
secondary check into fresh directories. All earlier scratch counts and
losses agreed. No active policy, threshold, protected check, schedule
or earlier forecast changed.
