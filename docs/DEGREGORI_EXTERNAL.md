# Independent geographic checks for the cell-to-diagnosis models

We assembled two blinded inputs for evaluation after model selection. The first keeps the European time period, site definition and age bands fixed while changing population. The second provides a separate check of what happens within the open 85+ group. Neither preparation script evaluates a candidate or outputs age-specific results to the console. The analyst selected registries by geography, period, site definition and exposure availability. Incidence shapes and model scores played no part in that selection.

## Matched geographic panel

Ferlay J, Colombet M and Bray F. [Cancer Incidence in Five Continents, CI5plus, IARC CancerBase No. 9](https://ci5.iarc.who.int/ci5plus/references/). Lyon, International Agency for Research on Cancer. We used the [October 2024 summary download](https://ci5.iarc.who.int/ci5plus/download/) version 2024 1.1, accessed 18 December 2026. The archive contains aggregated registry counts and annual population exposures. The [IARC dictionary](https://ci5.iarc.who.int/ci5plus/dictionaries/) defines cancer code 1 as all sites C00–C96 excluding C44. Use of the archive is subject to the conditions on the download page. Keep raw and derived tables outside version control.

We selected national or country-wide pools outside the previously analyzed Europe, US, Canada and Israel populations. We required complete annual coverage for 2008–2017, both sexes and all adult age bands including the 85+ category. The three chosen geographic units were defined before examining their rates. Other subnational registries remain outside this comparison.

| Geographic unit | Registry IDs | Coverage |
| --- | --- | --- |
| Australia, pooled registries | 3600299, 3600399, 3600499, 3600599, 3600699, 3600799, 3600899 | New South Wales and Australian Capital Territory together, Queensland, South Australia, Tasmania, Victoria, Western Australia and Northern Territory. These cover the six states and two principal territories. Coverage of external territories has not been established. |
| New Zealand | 55400099 | National record |
| Republic of Korea | 41000099 | National record only. Its nested city and regional registries are excluded. |

All nine use population code 99. Across nine registries, ten years, two sexes and thirteen adult age groups there were exactly 2,340 unique cells with positive exposure. Each included one all-cancer count and one exposure. We summed cases and person-years within country and age, then computed 100,000 times their ratio. This is an [age-specific annual rate](https://ci5.iarc.who.int/ci5plus/help/). It differs from a standardized rate, a count of people ever diagnosed or a cumulative probability.

**Non-overlap check.** We independently reconstructed the development table from all 15 European national records in the same source, using the registry code ending 000. Counts and person-years matched exactly in every one of the 18 groups. The source populations were Austria, Belarus, Croatia, Cyprus, the Czech Republic, Denmark, Estonia, Iceland, Ireland, Latvia, Lithuania, Malta, the Netherlands, Norway and Slovenia. This verifies the development aggregation and rules out geographic overlap with all four evaluation populations including Scotland at the registry level.

The original [study handoff](DEGREGORI_HANDOFF.md) documents prior US, Canadian and Israeli comparisons. We found no indication in the earlier incidence notes or scripts that the four new series were inspected. Geographic separation of aggregate data cannot exclude migration of individuals between populations or unrecorded use outside the project. These evaluations test transport to different populations. They do not supply individual-level evidence of clonal histories, differential screening or disease onset. The geographical series share the IARC processing conventions and calendar period.

## Scottish age groups beyond 85

Public Health Scotland, [Scottish Cancer Registry, SMR06](https://www.opendata.nhs.scot/dataset/annual-cancer-incidence). We used [5 Year Summary of Incidence at Scotland level](https://www.opendata.nhs.scot/dataset/annual-cancer-incidence/resource/0b163930-94e7-4ecd-9c8a-ba252dc1011c), combined 2020–2024, updated 18 August 2026 and accessed 18 December 2026. Contains public sector information licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).

We used the published all-sex age-specific registration rates for all cancer types C00–C97 excluding C44. The source has **two distinct older groups, 85–89 and 90+**. The latter remains open. The data support a comparison between these groups, without establishing a precise peak age or trends within 90+. The period includes pandemic-related disruptions to care. The site range includes C97, which the CI5plus all-cancer definition omits. Treat this as a separate generalization check and avoid pooling it with the matched panel.

The Scottish source supplies counts and rates. We reconstructed implied person-years as 100,000 times the count divided by its published rate, rounded to the nearest integer. Every reconstructed denominator in all 19 age groups and three sex categories was within 0.001 person-years of an integer. Male and female counts and implied exposures sum exactly to the all-sex record. The summed ages reproduce published counts and crude rates. The reported age-specific rates are retained directly. Treat implied exposures as a consistency check only.

## Reproduction

From the checkout root in the project environment, fetch missing snapshots once. Omit both download flags for offline verification. Repeated calls bind script and table hashes to separate manifests, allow regeneration of missing derived tables, and reject changes.

```sh
python -m scripts.deg_external --download
python -m scripts.deg_scotland --download
python -m pytest -q tests/test_deg_external.py tests/test_deg_scotland.py
```

The [CI5plus adapter](../scripts/deg_external.py) and [Scottish adapter](../scripts/deg_scotland.py) write under `output/deg-study/external/`. Each table has fields `country`, `age`, `cases`, `py`, `rate1e5`. Age 6 denotes 25–29 and age 17 denotes 80–84. In `panel.tsv`, age 18 is 85+. In `scotland.tsv`, age 18 is 85–89 and 19 is 90+. This Scottish coding differs from the CI5plus source age 19 for missing age, which was excluded. Verify each file against the corresponding `sha256` entry in `manifest.json` or `scotland-manifest.json` before scoring.

| Snapshot | SHA-256 |
| --- | --- |
| CI5plus_Summary.zip | `426143e944fd3efc6b5998a206457c57f4bf6747168eca1fbe9ec061cb1e19a5` |
| panel.tsv | `13808d89c8c2fe738decf83202d95c3f92402eebcdd71e49639e32a48a7279b7` |
| scotland.csv | `d652d27df5db5ebda2cf4dd689e53a7110426588a45799557bcbeeb26a90a699` |
| scotland.tsv | `39a0f7c48d7dbdcab5b76cf7d2110edd40f3906e93aa491b64f3fd774baba639` |

The following optional reconstruction checks only the previously examined European development counts and person-years.

```sh
python - <<'PY'
import zipfile
import numpy as np
import pandas as pd
from scripts.deg_external import ROOT, source

with zipfile.ZipFile(source(ROOT, False)) as archive:
    ids = pd.read_csv(archive.open("id_dict.csv"))
    raw = pd.read_csv(archive.open("data.csv"))
national = ids[(ids.CI5_continent == 5) & (ids.registry_code % 1000 == 0)]
assert len(national) == 15
rows = raw[
    raw.id_code.isin(national.id_code)
    & raw.age.between(1, 18)
    & raw.year.between(2008, 2017)
    & raw.sex.isin([1, 2])
    & (raw.cancer_code == 1)
]
assert len(rows) == 5400 and not rows.duplicated(["id_code", "age", "year", "sex"]).any()
cols = ["cases", "py"]
original = pd.read_csv("output/incidence-public-20261214/counts.tsv", sep="\t")
np.testing.assert_array_equal(rows.groupby("age")[cols].sum(), original.sort_values("age")[cols])
PY
```
