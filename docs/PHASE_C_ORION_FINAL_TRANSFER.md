# Independent transfer assessment of graph freeze 3

19 December 2026 · [Prospective protocol](PHASE_C_FINAL_TRANSFER_PROTOCOL.md) · [Export guard](PHASE_C_GRAPH_GUARD.md)

**Nine of twelve systems met the descriptive criterion.** The frozen pipeline forecast all four omitted events for 10 systems and withheld two systems before the guard. All 40 issued forecasts passed the start, finiteness and sampled sign checks. Eight events received no forecast. Both warnings are included in the scores.

| System | Decision | Events issued | Mean NMSE | Worst event NMSE |
|---|---|---:|---:|---:|
| bittern | Issued | 4/4 | 2.95e−18 | 4.68e−18 |
| briar | Abstained | 0/4 | — | — |
| glade | Abstained | 0/4 | — | — |
| iris | Issued | 4/4 | 0.028972 | 0.062483 |
| lens | Issued | 4/4 | 0.015627 | 0.033976 |
| marsh | Issued | 4/4 | 1.64e−18 | 2.78e−18 |
| nacre | Exact alias warning | 4/4 | 0.022545 | 0.057340 |
| radial | Issued | 4/4 | 1.35e−16 | 2.04e−16 |
| silver | Issued | 4/4 | **0.258303** | **1.033210** |
| stave | Issued | 4/4 | 2.23e−18 | 3.67e−18 |
| topaz | Issued | 4/4 | 6.77e−6 | 1.56e−5 |
| vesper | Competing supports warning | 4/4 | 0.019136 | 0.041021 |

Across the ten complete systems, the mean was 0.034459 and median 0.007817. The worst system, silver, had errors below 7e−14 on three events and 1.033210 on the fourth. That event also changed the initial readings alongside the forcing, so the experiment cannot isolate the cause. For briar and glade, the upstream search reported no verified joint fit within budget. Neither abstention proves the specification infeasible.

## Linked inputs

For nacre the two input histories were identical. For vesper they were exactly proportional at a different scale. Each relation held throughout fitting and forecasting. The [detector](../scripts/graph_release/aliases.py) groups identical histories within a single signal role. Only nacre triggered that detector. Vesper received its warning because several candidate supports fit adequately at the same cost. Neither experiment varies the linked drivers independently. Good predictions here leave their individual effects unresolved.

## Design and verification

The evaluator registered twelve new noise-free synthetic systems before releasing their packets. Each had twelve fitting events and four omitted events. Two separate numerical integrations agreed within 4.49e−11 absolute units. The constructor committed its procedure before disclosure, then sealed all primary decisions before reading prediction schedules. Only known signals and exact initial target readings were supplied at forecast time. No official validation or test outcomes entered the exercise.

For each target, divide the event MSE including time zero by its population variance over all fitting samples. Average equally over targets and then over the four events. A system requires four valid forecasts and mean NMSE at most 0.10 to count toward the numerator. The denominator stays twelve. The evaluator verified all packet hashes, training IDs, disjoint omissions, decisions and receipts, repeated all 14 primary and alternative guard checks, and reproduced every issued singleton forecast exactly without refitting. A separate arithmetic implementation confirmed the scores. This single purposive panel measures forecast transfer. It cannot establish the effect of adding the guard, unique causal attribution or performance on unseen benchmark families.

| Registration | Identifier |
|---|---|
| Frozen release | `4e994af9b1524c79e65961d245c3892df67c73bb` |
| Challenge SHA-256 | `8f9e923ee4bc9c9300ecbd14e14be8cd27e0ac921ba545827d5bf595a2b64770` |
| Decision seal | `37ce7d73968bee25db6bf35b65355e476114496fbfadea45ed847e69740d9b35` |
| Receipt seal | `78a5eef23c56d01e5fccad12ec449b03c3d90af958bbaccf7e8169e57418e41d` |
| Predictions SHA-256 | `dd34ec00aa33f89ece0c59da14d11e184a829216c6d06ee863580161df26e154` |
| Local scores SHA-256 | `a6d61e6fb295811692beaf7bdf57efc54b798841da84d5031c9822d48ca283c5` |

The local numerical summary is `output/orion-freeze-20261219/blind-4/scores.json`. Reference curves, generators and omitted readings are excluded from version control.
