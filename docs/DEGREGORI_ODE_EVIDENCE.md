# Which cellular quantities can the ODE treat as observed?

**A driver count is a poor proxy for diagnosis status.** A previously undiagnosed clone with four events could still be on the path to an acute myeloid leukaemia (AML) diagnosis. In a new extraction from prediagnostic blood, four future AML cases already showed four sequence changes assigned to the same inferred clone in a single draw at least four years before the AML record. The sequence observations are real, while sharing a clone is an inference. The malignant founder was not established by this check.

## Observation map

| Quantity | Data available | Appropriate use |
|---|---|---|
| Mean fraction of cells with at least one, two, three or four drivers in the simulated pool | [Weekly reference simulations](DEGREGORI_REDUCTION.md) with the [finite-population checks](DEGREGORI_FINITE.md) | Direct numerical targets for a deterministic reduction, including changes in capacity and mutation rate. These targets inherit the simulator's assumptions. |
| Frequency of a specific blood variant through time | [Fabre et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9177423/) and [local data protocol](DEGREGORI_EVIDENCE.md) | Fit a marked clone only with an observation model. Under diploidy, heterozygosity and unbiased sampling the expected variant allele fraction is half the fraction of sampled cells carrying that marker. Two variants can share a clone. Summing their frequencies can double-count cells. |
| Marker-positive and marker-negative cells in marrow | [Jakobsen et al.](https://pubmed.ncbi.nlm.nih.gov/38917807/) and [existing extraction](DEGREGORI_EVIDENCE.md) | Cross-sectional genotype composition in a selected sample. A single observation per donor cannot determine growth or extinction. |
| Named variants detected together and inferred driver count per clone before AML | [Watson et al.](https://www.nature.com/articles/s41586-026-11269-x), summarized below | Retrospective constraint on the interpretation of a diagnostic event. The source used the entire observation history, including proximity to AML, during inference. Exclude these quantities from parameter fitting and predictive scoring. |
| Recorded cancer incidence | [CI5plus](DEGREGORI_EXTERNAL.md) | New primary registrations per person-time. An all-site curve supplies no participant-level links to blood or marrow. |

I checked the existing [blood adapter](../scripts/deg_blood.py) on the training partition. Its first-visit filter and requirement for follow-up yield 831 follow-up measurements of 285 markers in 161 donors, a subset of the 1,684 training measurements before those filters. The older validation and test partitions were left alone. A future model tracking a marked lineage could reuse this adapter. A generic class of all cells with a given driver count does not correspond to any one marker. This distinction also prevents treating the probability of observing a clone in a person as the fraction of cells in a pooled tissue.

## Prediagnostic evidence from UKCTOCS

[Watson, Poon, MacGregor and colleagues, Nature (2026)](https://doi.org/10.1038/s41586-026-11269-x) studied serial samples from 47 women with subsequent AML, diagnosed at ages 53–83, and 46 controls. We used their [Supplementary Tables 6, 8 and 10](https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-026-11269-x/MediaObjects/41586_2026_11269_MOESM3_ESM.xlsx), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The aggregates and sensitivity calculations below are our adaptations.

Table 10 provided all denominators, including people without detected clones. There are 46 reciprocal pairs and one further case. Table 8 lists 222 inferred clone assignments. We used the full mutation set per participant per row, since the numerical clone label repeats in some participants. For each person we computed the maximum count in any one assigned clone, including side branches. We counted each person once at every threshold reached.

| Events in one inferred clone | At least 1 | At least 2 | At least 3 | At least 4 |
|---|---:|---:|---:|---:|
| Cases, including proposed missing events | 42 | 29 | 17 | 8 |
| Controls, including proposed missing events | 33 | 4 | 1 | 0 |
| Cases, named events only | 42 | 26 | 16 | 7 |
| Controls, named events only | 33 | 3 | 1 | 0 |

The first row reproduces Figure 4b. The named-event sensitivity removes standalone X and Z tokens representing proposed missing drivers. It retains named chromosomal changes. These are still inferred co-occurrences. The study also uses a separate simulated endpoint requiring a single clone with four drivers to exceed half the population before age 85. Counting driver events alone does not test that endpoint.

### Timing check using sequence observations

Table 6 records 959 sequence calls. We matched each gene and protein change to the same participant's Table 8 events, including the internal tandem duplication. We restricted the following calculation to sequence calls, excluding chromosomal events and unnamed drivers. For a given sample, count either all qualifying changes or the largest intersection with one inferred clone. Take each person's maximum across eligible samples. We never combine variants from different draws to reach a threshold.

| People with at least four qualifying sequence variants | Future AML cases, out of 47 | Controls, out of 46 |
|---|---:|---:|
| Anywhere in one draw | 17 | 2 |
| In one draw and assigned to the same clone | 5 | 0 |
| Same clone and draw, at least 12 months before AML | 4 | — |
| Same clone and draw, at least 48 months before AML | 4 | — |
| Same clone and draw, at least 60 months before AML | 3 | — |

We used at least three variant reads per sequence change as a descriptive sensitivity screen. Requiring one, five or ten instead still gave five cases with four co-detected changes assigned to one clone at any draw. The number meeting that criterion at least four years before diagnosis was four, four and three respectively. Lead times use completed months from Table 6. Controls lack their own AML date. The denominators count all participants, so a person without an early sample cannot contribute a positive observation at that lead. This gives counts of documented examples, with no correction for sampling opportunities.

**Limits.** The authors used trajectory correlations, estimated growth, event timing and other information to reconstruct clones. A shared blood sample does not demonstrate all events in one cell. A future AML may arise in another branch. Diagnosis dates denote the first recorded AML and can follow biological onset. Previous cancers or treatment were possible. Neither the sampling design nor this extraction estimates the hazard among all people carrying four drivers, and these data cannot test an incidence decline after age 85.

## Implication for the diagnostic equation

A lineage that already acquired its fourth event cannot acquire its **first** fourth event again. This counting identity says nothing about whether the lineage can still generate a first clinical diagnosis. If a modeled transition seeds an undiagnosed lesion, one option is a pending state with input equal to that transition flow and output proportional to pending abundance. That adds an explicit waiting time. A real diagnosis model should keep track of whether a relevant event has already been counted, or state why repeat events are negligible. The evidence above does not identify a universal threshold, a common waiting time or a uniquely preferred ODE.

## Reproduction

```sh
python -m scripts.deg_ode_evidence --download
python -m scripts.deg_ode_evidence
python -m pytest -q tests/test_deg_ode_evidence.py
```

The [adapter](../scripts/deg_ode_evidence.py) pins the workbook SHA-256 to `3c29ce0f7111c90420db1693dccb441c9f09e8f3a54c9478570cb31e35b561cb`. It verifies chronology and participant links, checks that sequence events agree across tables and compares the case counts with Figure 4b. The local `output/deg-study/ode-evidence/` directory stores the downloaded workbook, `manifest.json` and `aggregate.json`. The latter contains counts at nested thresholds 1 through 4 for each filter and lead. Runs reuse the verified workbook, recreate missing summaries and reject changed checkpoints. No individual-level files are exported from the workbook.
