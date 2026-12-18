# Independent measurements for the DeGregori investigation

Two complementary datasets constrain how we interpret normal and mutant cells.
The blood series follows individual markers over time. The marrow survey
distinguishes cells by genotype in a single sample per person. Neither cohort
measures both processes in the same people.

## Longitudinal blood measurements

We used [Fabre et al., Nature (2022)](https://www.nature.com/articles/s41586-022-04785-z)
and their [public analysis files](https://doi.org/10.6084/m9.figshare.15029118).
The unit of analysis is a donor and a specific autosomal variant.
The identifier `clone_id` refers to this combination. Different variants
can occur in the same cells, so these trajectories cannot be added to obtain a
total mutant fraction. Uncertainty estimates should group by donor.

The original `ALLvariants_exclSynonymous_Xadj.txt` contains 394 donor labels.
We removed the four donors in `excluded_individuals`, ranked the remaining
390 by the SHA-256 hash of `deg-fabre-v1:` followed by the source ID, and
reserved the first 78 for final testing and the next 78 for validation.
We kept those assignments when applying the second published filter,
`excluded_individuals_lymphocyte`. Both filters appear in the
[authors' loader](https://github.com/josegcpa/clonal_dynamics/blob/HEAD/Scripts/vaf_dynamics_functions.R).
All visits and variants from a donor stay together. The resulting fractions
among eligible donors may differ from 60/20/20.

We retained autosomal genes in the published `included_genes` list, excluding
chromosome X to avoid sex-specific read adjustments. We did not fit the
authors' domain or truncation categories. Each row gives pseudonyms for the
donor and variant, gene, age in years, variant allele fraction (VAF),
alternate reads and total depth. We used the ratio of reads to preserve
precision. The source's displayed VAF differed from that ratio by at most
0.00025. We retained zero alternate counts. A zero count at finite sequencing
depth does not establish extinction.

The training partition contains 184 eligible donors with 419 marker series
and 1,684 measurements from age 55.47 to 103.10 years. Of these donors, 122
provided at least one measurement at age 80 or older. TET2 and DNMT3A account
for 144 and 109 series respectively. There are 147 zero alternate counts.

The source study selected variants detected at any visit and queried those
sites across visits. The published gene panel also reflects cohort-wide
analyses. This makes the holdout an internal comparison of trajectories for
known markers. It cannot validate prospective discovery of new mutations,
population prevalence or malignancy risk.

Doubling VAF estimates the fraction of sampled blood cells carrying a marker
only under assumptions including diploidy, heterozygosity, absence of copy
number changes and unbiased read sampling. Different stem cells may contribute
unequally to circulating lineages. Absolute marrow cell numbers, tissue
fitness and malignant progression remain latent.

## Independent marrow measurements

[Jakobsen et al., Cell Stem Cell (2024)](https://pubmed.ncbi.nlm.nih.gov/38917807/)
published [single-cell metadata](https://doi.org/10.25446/oxford.23576262.v1)
under CC BY 4.0. We summarized cells labeled as individual cells that passed
transcriptome quality control in the HSC/MPP cluster (hematopoietic stem cells
and multipotent progenitors). We counted WT-CH and WT-control labels as
wild type at the assayed sites. We counted DNMT3A and TET2 labels, including
compound genotypes, as mutant. We excluded undetermined genotypes from each
fraction and retained their counts.

| Group | Donors | Wild type | Mutant | Undetermined |
|---|---:|---:|---:|---:|
| Clonal hematopoiesis | 9 | 2,622 | 810 | 240 |
| Controls | 4 | 1,279 | 0 | 0 |

Among the nine selected cases aged 55.1–89.9 years, the median within-donor
mutant fraction among classified cells was 32.86% (range 2.21–76.21%).
This confirms that cells with different marker genotypes coexist in these
samples. The study design cannot measure their relative growth rates from
these counts or establish a population age trend. Control labels describe
the study's classification, without proving the absence of all mutations.
The marrow observations were kept separate from fitting and donor holdouts.

## Reproduction

From the checkout with the project environment active, run

```sh
python scripts/deg_evidence.py --download
python scripts/deg_evidence.py
python -m pytest -q tests/test_deg_evidence.py
```

The first command uses `curl` to fetch missing public files and verifies pinned SHA-256
hashes before parsing. The second rebuilds from local sources offline.
Outputs under `output/deg-study/evidence/` include separate train, validation
and test CSV files, a donor-level marrow CSV, a training and marrow summary,
and `sha256.json` covering sources, script and derived files. Restarting
reuses verified inputs and atomically replaces only incomplete or changed
derived files. A changed source causes an error. The deterministic pseudonyms
allow linking records within this analysis and do not guarantee anonymity.
Keep the individual records local.
