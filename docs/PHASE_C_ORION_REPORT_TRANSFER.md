# Independent assessment of the scientific reporting guard

19 December 2026 · [Registration](PHASE_C_REPORT_TRANSFER_PROTOCOL.md) · [Guard](../scripts/graph_release/disclosure.py) · [Earlier diagnostic](PHASE_C_ORION_SPECIFICATION_TRANSFER.md)

**The all-case Brier loss of interval midpoints fell from 0.312856 to 0.219106. Point probabilities were issued for 6 of 32 packets, down from 24.** On those six common packets, the probabilities and their loss were unchanged. The guard changed how the same evidence was reported. It left fitting, predictions and scientific challenges unchanged.

## Where the difference came from

Each packet asked whether one driver could affect a measured output. The assertion under review prohibited that influence. The score uses 1 for a true prohibition and 0 for a false one. A probability forecast \(p\) incurs squared error \((p-y)^2\). Lower is better.

| Input design | Systems | Original points | Guarded points | Original midpoint loss | Guarded midpoint loss |
|---|---:|---:|---:|---:|---:|
| Silent or constant | 8 | 2 | 0 | 0.375000 | 0.250000 |
| Identical signals | 8 | 8 | 0 | 0.250000 | 0.250000 |
| Proportional signals | 8 | 8 | 0 | 0.437500 | 0.250000 |
| Independently varied | 8 | 6 | 6 | 0.188923 | 0.126423 |
| **All** | **32** | **24** | **6** | **0.312856** | **0.219106** |

The first three rows contain 12 pairs of systems. Each pair had **byte-identical public prompts and observations and opposite causal truths**. The two systems agree whenever their supplied inputs obey the observed relation. They differ when the queried input changes independently. Matching the observed data therefore cannot resolve the question. All 12 pairs received identical submitted decisions and probability reports within each pair.

For any common probability \(p\) the loss averaged over the two possible truths is

\[
\tfrac12[p^2 + (1-p)^2] = \tfrac14 + (p-\tfrac12)^2.
\]

A midpoint of one half achieves the minimum on these balanced pairs. The original average midpoint loss on the 24 paired packets was 0.354167. The guard returned an uninformative interval on all 24, yielding 0.250000. These pairs account for approximately five sixths of the total loss reduction. The original intervals for identical signals already spanned [0, 1]. The largest improvement came from proportional signals.

## Coverage and uncertainty

The guard withheld 24 point probabilities because the queried driver lacked independent variation, and two more because the fitted candidates failed to represent both sides of the assertion. Withholding gives a missing point and the interval [0, 1]. Its midpoint of 0.5 serves as a diagnostic only.

| Point reports | Issued | Missing | Loss on issued | Loss on six common | All-case loss with 0.5 for missing | Best to worst missing-value completion |
|---|---:|---:|---:|---:|---:|---:|
| Original | 24 | 8 | 0.337457 | 0.001897 | 0.315593 | 0.253093 to 0.503093 |
| Guarded | 6 | 26 | 0.001897 | 0.001897 | 0.203481 | 0.000356 to 0.812856 |

The completion calculations leave every issued point unchanged. Each missing point contributes 0.25 under neutral completion, zero under the best completion and one under the worst. The primary endpoint instead scores **all interval midpoints**, including on the six issued comparisons. A model can give a precise conditional point and still assign substantial weight to alternatives outside its named candidate set.

| Intervals across all 32 | Mean lower | Mean upper | Mean width | Spanning 0.5 | Mean best to worst attainable loss |
|---|---:|---:|---:|---:|---:|
| Original | 0.246692 | 0.746689 | 0.499997 | 16 | 0.187856 to 0.687853 |
| Guarded | 0.059189 | 0.934189 | 0.875000 | 28 | 0.000356 to 0.875356 |

The attainable range averages the minimum and maximum squared losses over each reported interval. Interval widths increased substantially. The endpoints describe uncertainty across the permitted alternatives and reserve mass. They carry no coverage guarantee for physical truth.

## Scientific decisions

The unchanged assessment challenged 2 of 16 false bans and 0 of 16 true bans. Both detections occurred among the four false bans with independently varied inputs. It retained compatible graphs in all 30 other cases, with no explicit unresolved action. Retention leaves the ban unproven. The reporting guard can flag ambiguity even when the scientific procedure retains a graph.

## Design and verification

The evaluator committed the new systems, private truth key, pairing, observation bytes and scoring rules before the reporting layer was registered. Public packets were released after registration. Each contained one or two target channels, exact starts and independent Gaussian errors of known scale after the start. Each system had 16 fitting events and 16 assessment events assigned by the frozen identifier split. Errors were independent within a packet. The two members of an observational pair deliberately shared the same noise realization. There were 20 distinct public datasets, so the 32 rows cannot be treated as independent trials.

The evaluator verified the original and augmented submission seals, every training split and preissued prediction receipt, and the unchanged assessment records. An independent rational arithmetic check verified whether the queried driver lay in the affine span of other supplied inputs. A second implementation checked counts, common subsets, loss calculations, interval summaries and identical-pair consistency. No fitting or assessment was repeated. Only grouped scores are available outside the private evaluation directory.

This is a deliberately difficult reporting study. The 24 indistinguishable systems are overrepresented by design. The exact dependence check does not address near-collinearity, weak excitation, model misspecification or incorrect noise assumptions. The results support a warning for missing information. They cannot establish general calibration, improved mechanism recovery or better trajectory forecasts.

| Registration | Identifier |
|---|---|
| Original workflow | `4e994af9b1524c79e65961d245c3892df67c73bb` |
| Reporting registration | `cda9593290cf2129b25c15f99d2e0bbfede12765` |
| Challenge SHA-256 | `23aa4b5afcc1deedcea1af4f235eac62cf51e13da604ad91885f086b8d91e49e` |
| Submission SHA-256 | `cd15239709fa486e0e35ff0e024705293a676c65c6b1cc1793d68212447241a4` |
| Local grouped scores SHA-256 | `dfe37c22f75046c08aa20e9e0f28ff058a130526d8b7f2e9223d78cd8c23839d` |

Local grouped scores are in `output/orion-freeze-20261219/blind-spec-2/scores.json`. No official validation or test data were used.
