# England 2019 · Separate 85–89 and 90+ incidence groups

The [NHS Digital national release for England, 2019](https://digital.nhs.uk/data-and-information/publications/statistical/cancer-registration-statistics/england-2019), published 21 October 2021, provides an additional age-specific comparison. The [incidence workbook](https://files.digital.nhs.uk/DF/6C15F5/Incidence_reference_table_final.ods) draws on National Disease Registration Service data collected by the NHS from patients as part of their care. Contains public sector information licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).

England lies outside the [15-country development pool](DEGREGORI_EXTERNAL.md) and the [additional 34 registries](DEGREGORI_ODE_PANEL.md). Scotland was examined separately, using a different registry and a later period. The UK was excluded from both earlier CI5plus extrapolation panels. I found no earlier use of this England series in the incidence scripts or study reports. Named catchments and dates can establish geographic separation of tables. They cannot exclude migration of individuals across areas or exposure to the data outside this project.

I selected England for its geographic separation, an all-site definition close to the European series and two older groups. I checked the layouts of the 2023 and updated 2022 machine-readable national tables first. The releases checked supplied all-age standardized rates. The 2019 ICD-10 workbook provides suitable age-specific strata and predates the pandemic. Selection and preparation used metadata and coverage without reviewing age-specific outcomes above 84 or model performance. The adapter checks all records, including the oldest groups, programmatically and prints only a group count and manifest digest. Keep the extracted rates out of model design and estimation. Freeze forecasts before opening the outcome table.

## Endpoint and construction

In Table 1 take England, geography E92000001, all deprivation quintiles, age-specific incidence of ICD-10 C00–C97 excluding C44. The main European CI5plus series stops at C96. C97 includes independent multiple primary malignancies. The English data describe a single calendar year rather than a ten-year average. The estimates concern new cancer registrations per 100,000 population over that year. They are not a longitudinal measure of lesions.

Select the published male and female records for each five-year group beginning at ages 25 through 85 and the final open group beginning at 90. The code checks for one record per sex and age, 28 records in total. It does not average the rates equally across sexes. For count $n_s$ and reported rate $r_s$ in sex $s$, compute

$$
Y_s = 100000 n_s / r_s, \qquad R = 100000 \frac{\sum_s n_s}{\sum_s Y_s}.
$$

The reported rates have one decimal place. The derived $Y_s$ approximate the original population exposures. They should not be treated as independently measured person-years. Replacing each $r_s$ by $r_s-0.05$ or $r_s+0.05$ gives bounds on $R$ under nearest-tenth rounding because $R$ is increasing in each rate. These bounds describe rounding only. They are not sampling confidence intervals. The last band has no published upper bound in this table. Document any finite interval used for a model average over 90+ and retain a separate sensitivity calculation.

## Reproduction

Run in the project environment from the checkout root. The first command fetches the source only when absent. Subsequent runs check the source, manifest and derived table offline.

~~~sh
python -m scripts.deg_hybrid_panel --download
python -m scripts.deg_hybrid_panel
python -m pytest -q tests/test_deg_hybrid_panel.py
~~~

[Extraction code](../scripts/deg_hybrid_panel.py) writes the local cache under `output/deg-study/hybrid-panel/`. After forecast lock, `load()` returns a DataFrame of age lower bounds, pooled rates, registration counts, implied exposure and rate rounding bounds. Raw and derived tables stay out of Git.

| Local file | SHA-256 |
|---|---|
| england19.ods | `9bad330f30e03e83f5abd2fb9ef206c4fba261787d16ee5941fff31e90a509e0` |
| england19.tsv | `e49e827bf6a5207a4e30f636b5d6fd1a88bb4768b7be98dac1a92f0d871fe4c5` |
| manifest.json | `a98df24921200fbc19a2ec41536fa4fbfde63a4bca2c3579a3040f0f2b217944` |
