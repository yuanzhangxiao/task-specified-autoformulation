# Independent check of graph prohibition reviews

19 December 2026 · [Registered procedure](PHASE_C_SPECIFICATION_TRANSFER_PROTOCOL.md) · [Submission driver](../scripts/graph_release/statement_transfer.py) · [Assessment](../scripts/graph_release/adjudicate.py)

**The frozen procedure challenged 6 of 14 false prohibitions and 0 of 10 true prohibitions.** It retained compatible graphs on the other 18 packets, including eight with false prohibitions. No packet returned an explicitly unresolved action. A retained graph leaves the scientific assertion open.

| Preassigned procedure | Packets | False bans challenged | True bans challenged | Retained | Unresolved actions |
|---|---:|---:|---:|---:|---:|
| Independent Gaussian | 16 | 4/9 | 0/7 | 12 | 0 |
| Paired signs | 8 | 2/5 | 0/3 | 6 | 0 |
| All | 24 | 6/14 | 0/10 | 18 | 0 |

The 18 packets with ordinary matched input changes accounted for all six challenges (6/10 false bans and 0/8 true bans). The six controls with identical drivers, a silent driver or very weak excitation produced no challenges (0/4 false and 0/2 true). The procedures received different cases. Their counts do not establish which test is better. The 0.025 error level applies within a packet under its stated assumptions. The pilot is too small to establish calibration.

## What the probability estimates mean

The question was whether input `u` could affect output `y` if varied independently. For Gaussian packets the procedure reported the probability of the **ban holding** among named models only when both positions were represented. A separate interval allows reassignment between identical signals in the same role and either interpretation of the reserve probability. Its endpoints depend on the fitted model roster and weights. Paired tests did not supply probabilities.

| Gaussian design | Named Brier (available) | Mean lower | Mean upper | Mean width | Midpoint Brier (available) |
|---|---:|---:|---:|---:|---:|
| Ordinary matched | 0.03769 (11/12) | 0.34090 | 0.34090 | <1e−12 | 0.03455 (12/12) |
| Identical drivers | 0.33079 (2/2) | 0 | 1 | 1 | 0.25000 (2/2) |
| Silent input | unavailable (0/2) | ≈1 | ≈1 | 0 | 0.50000 (2/2) |
| All Gaussian | 0.08278 (13/16) | 0.38067 | 0.50567 | 0.12500 | 0.11966 (16/16) |

The Brier loss is the squared difference between a forecast probability and the true-ban indicator. Lower is better. Averaging the smallest and largest attainable losses over the 16 individual intervals gave 0.08841 and 0.21341, respectively. On the same 13 cases with named probabilities, the midpoint loss was 0.07035 in a descriptive follow-up. Only the two identical-driver intervals spanned one half.

**A silent input exposed a gap.** If `u` stays zero, a model that ignores it and one that responds when it becomes nonzero can produce identical observations. In both silent controls the named roster lacked a two-sided comparison. Both interval endpoints exceeded 0.9999999999999 in each control, although one ban was false. The [alias calculation](../scripts/graph_release/aliases.py) can redistribute weight across interchangeable inputs. It cannot assign substantial mass to an absent explanation if the reserve has negligible weight. These bounds describe sensitivity within the modeled alternatives. They are unsuitable as confidence limits on physical truth. A future report should explicitly flag insufficient excitation and one-sided support before interpreting narrow bounds.

## Methods and integrity

The evaluator generated 24 fresh synthetic training packets with one or two measured outputs, exact initial readings and one assertion per packet, `u cannot affect y`. Truth was checked from the full linear dynamics, including any indirect state paths, under freely varying inputs. It was committed with the scorer before disclosure. No previous transfer outcomes or official validation or test data entered this pilot.

The frozen identifier split assigned 16 events to fitting and 16 to assessment per packet. Each half had eight disjoint matched pairs with equal starts and equal background driving signals. Only the experimental design determined which pairs supplied a contrast. The Gaussian rule used independent errors of known scale after the start. The paired rule used independent events with temporally correlated Gaussian errors and a known marginal scale. Whole-pair differences were sign symmetric under the null. A challenge required the scientific action `review_prohibition`. Numerical refusals and small posterior probabilities alone did not qualify.

The evaluator verified the 24 public packet hashes, fit and assessment memberships, preissued prediction receipts, export identities, registered rules and submission fields. Separate array arithmetic reproduced the counts, endpoint summaries and losses. Neither assessment nor fitting was repeated. The local grouped summary is `output/orion-freeze-20261219/blind-spec-1/scores.json`. Individual labels and generator code remain private.

| Registration | Identifier |
|---|---|
| Frozen workflow | `4e994af9b1524c79e65961d245c3892df67c73bb` |
| Submission driver | `bcc8459de4a0905d88001dc585c7e65e34255dd9` |
| Protocol SHA-256 | `9ca8f1cef848781631f411caa8d2603f8d30f59daf5269d6c05bf0616f87e7c0` |
| Submission SHA-256 | `145fb5dc5d72b872bd802bf06bf1e12163b58e3ac9f1f987c7f28facd8dba664` |
| Grouped scores SHA-256 | `2030ef4f86ed9b3f158958bd623cfc3d4b87df5febc21bce17010c1bafbac42a` |
