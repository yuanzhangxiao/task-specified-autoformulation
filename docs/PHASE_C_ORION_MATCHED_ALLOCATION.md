# Do residual edits earn four extra fits?

19 December 2026 · Independent blinded forecast panel 5 · [Preregistered comparison](PHASE_C_MATCHED_ALLOCATION_PROTOCOL.md) · [Allocation code](../scripts/graph_release/allocation.py)

**All four policies passed the same 14 of 16 systems.** In the primary comparison, residual revision improved on broader search once, tied 11 times and did worse twice. The one gain reduced mean system NMSE by only 0.000000265. Reranking edits by coefficient transfer recovered both losses, but also introduced two regressions and one inaccurate forecast on a previously uncovered system. I would retain the current release and keep the two edit rankings experimental.

## Design and verification

The independent panel used 16 new, noise-free systems, each with 12 fitting events and four withheld events. Eight systems had two outputs and eight required a hidden pathway. These groups overlap. Each event had 33 samples and one to three drivers, held at the left endpoint between samples. The exact measured starts of withheld events lay in the training convex hull. Schedules changed pulse levels, order, gaps and overlap. Two reference integrations, DOP853 restarted at input changes and RK45 restarted on each interval, agreed within the registered absolute tolerance of 2e-9. No official validation or test data entered this study.

The study isolated continuous construction and fitting. Each system used the same eight fitted parents in all four policies. **Prefix** stopped there. **Breadth** fitted the next four initial candidates. **Revision** fitted the first four edits ranked by residual loss and cost. **Transfer** reranked the entire edit pool by how well linear coefficients fitted without one training event predicted its increments, then fitted four edits. The operators and nonlinear seeds already used all training events, so this ranking alone cannot estimate independent forecast error. All policies could keep the parent or abstain.

The evaluator verified the registration, public inputs, all decisions, fit records, guard checks including retained alternatives, and the joint receipt before scoring. All 228 issued forecasts reproduced exactly in single-event replay. The remaining 28 event slots were abstentions. No attempted prediction failed. A second calculation using scalar arithmetic checked the scores and all six paired comparisons. There was one submission, with no reselection.

For each target, divide the mean squared error over all samples, including the start, by its population variance pooled over training samples. Average equally over targets, then over the four events. Forecasts had to be finite, obey declared signs at every sample and match each supplied start within `1e-9 × (1 + |start|)`. A pass required four valid forecasts and mean system NMSE at most 0.10. Abstentions count against coverage and passes and receive no numerical loss.

## Coverage and accuracy

Warnings accompany issued forecasts. Complete-set columns use each policy's own coverage. The shared mean uses the identical 14 systems in every row.

| Policy | Pass / 16 | Complete / 16 | Events / 64 | Warnings | Abstentions (systems) | Changed primary vs prefix |
|---|---:|---:|---:|---:|---:|---:|
| Prefix | 14 | 14 | 56 | 6 | 2 | — |
| Breadth | 14 | 14 | 56 | 7 | 2 | 2 |
| Revision | 14 | 14 | 56 | 6 | 2 | 4 |
| Transfer | 14 | 15 | 60 | 6 | 1 | 4 including one new forecast |

| Policy | Shared mean | Complete mean | Complete median | Worst complete system | Worst issued event |
|---|---:|---:|---:|---:|---:|
| Prefix | 0.004615 | 0.004615 | 7.19e-14 | 0.028196 | 0.071142 |
| Breadth | 0.003853 | 0.003853 | 7.19e-14 | 0.028196 | 0.071142 |
| Revision | 0.005282 | 0.005282 | 7.24e-14 | 0.037413 | 0.130506 |
| Transfer | 0.003643 | 0.017843 | 1.43e-13 | 0.216645 | 0.432480 |

Transfer alone forecast **mixer**, without a warning. Its four-event mean was 0.216645 and its worst event reached 0.432480. This explains the gap between its shared and complete means. All policies withheld **gale** because the search found no verified joint fit within budget. No policy covered all 16 systems.

## Paired results

Each comparison has 14 joint completions. Changes are second minus first, so a negative mean favors the second policy. A tie requires an absolute difference at most `1e-10 + 1e-6 × max(first, second)`. All six median changes were zero. No comparison gained or lost any passes.

| First → second | Improved | Tied | Worse | Mean change in system NMSE |
|---|---:|---:|---:|---:|
| Breadth → Revision (primary) | 1 | 11 | 2 | +0.00142881 |
| Revision → Transfer (secondary) | 2 | 10 | 2 | −0.00163958 |
| Breadth → Transfer | 1 | 12 | 1 | −0.00021077 |
| Prefix → Breadth | 2 | 12 | 0 | −0.00076109 |
| Prefix → Revision | 2 | 11 | 1 | +0.00066772 |
| Prefix → Transfer | 2 | 11 | 1 | −0.00097187 |

These are all the systems where the selected primary or coverage changed. Nine other systems retained the same primary throughout.

| System | Prefix | Breadth | Revision | Transfer |
|---|---:|---:|---:|---:|
| cairn | 0.02015764 | 0.01987909 | 0.03741265 | 0.01683197 |
| lilac | 0.01599278 | 0.00561604 | 0.00808604 | 0.00561604 |
| feldspar | 0.0000988502 | 0.0000988502 | 0.0000985856 | 0.0000988502 |
| pine | 0.02819564 | 0.02819564 | 0.02819564 | 0.02829193 |
| prism | 1.43e-13 | 1.43e-13 | 1.45e-13 | 1.43e-13 |
| mixer | — | — | — | 0.21664524 |

On **cairn**, the worst revision event reached 0.13051, compared with 0.06482 for breadth and 0.05722 for transfer on the same schedule. The four-event average still passed. On **lilac**, revision improved over the prefix but left more error than breadth. Transfer lost revision's small gain on **feldspar** and worsened **pine**. Its entire paired advantage over breadth came from **cairn**. The private figure illustrates the two largest spreads among common completions and the extra coverage on mixer. The examples were selected after scoring for explanation only.

## Work and interpretation

Every extension used four additional slots per system, each with the same cap of 60 solver evaluations plus a conditional allowance of 24. Failures consumed their slot. The two edit rankings shared only 9 of 64 extra choices across 4,040 eligible nominations. Each policy is charged for its own slots, including reused fits.

| Policy | Charged fits | Accepted fits | Solver evaluations | Sum of timed fit slots (s) |
|---|---:|---:|---:|---:|
| Prefix | 128 | 85 | 2,555 | 10.324 |
| Breadth | 192 | 138 | 4,583 | 18.059 |
| Revision | 192 | 140 | 3,813 | 14.391 |
| Transfer | 192 | 142 | 4,822 | 20.472 |

Across the study, 311 distinct fit slots took a summed 31.683 seconds. Recorded parent screening, edit generation and transfer ranking added 11.007, 3.884 and 2.288 seconds respectively. These durations include slot bookkeeping and exclude other orchestration. The experiment matched fit opportunities. Actual evaluations and elapsed work varied.

The very small medians and few changed decisions leave limited room to distinguish the policies. This small, deliberately varied panel supports reporting individual harms alongside mean error and coverage. It gives little evidence that allocating all four fits to residual edits should become the default. It cannot establish general superiority or a causal mechanism for the errors.

## Audit identifiers

The study registration was committed as `db121ea8b409a3f3082b83314d789425b12801c3` before releasing the inputs. The decision and receipt identifiers below are embedded artifact seals. The protocol and score identifiers are file SHA-256 digests.

| Artifact | Identifier |
|---|---|
| Protocol | `3ecf1013adbfb30b3d86fbc17999a39b3d1fbbde3fa54bbd0ab9a307a909df21` |
| Allocation implementation | `40e7d67055350b093ed24d141cbddf73adb97fc6c8eecab64235b8fd51f928d4` |
| Joint decision | `55e29415a93df6c49b79788ddcb733454386e0bfd2ff37ec0cc90f24f4f08feb` |
| Submission receipt | `0c24b94ba34b0e2a538b63eb930e285c79674b92e73e1b75edffc62eb4e958d9` |
| Independent scores | `ae911cd52d7a6a5f4c85aafa1b65ea8a34a09f582e4f3304b94411410d758379` |
