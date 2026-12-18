# Additional 85+ endpoints for the ODE study

This panel reserves one older-age outcome per **34 additional geographic
registries in eight countries**. It tests how a rule fitted to local age
groups through 84 predicts the open 85+ group. These are cross-sectional
age profiles. The new observations come from previously unused catchments in
countries represented in the [earlier comparison](DEGREGORI_BRIDGES.md).
They share a source and period, and no cell states are measured.

## Source and selection

We used Ferlay J, Colombet M and Bray F, [CI5plus, IARC CancerBase No. 9](https://ci5.iarc.who.int/ci5plus/references/),
International Agency for Research on Cancer, Lyon. The [October 2024 summary
archive](https://ci5.iarc.who.int/ci5plus/download/) (version 2024 1.1,
accessed 18 December 2026) and its [dictionaries](https://ci5.iarc.who.int/ci5plus/dictionaries/)
are the same as in the [external data notes](DEGREGORI_EXTERNAL.md). Its
SHA-256 is `426143e944fd3efc6b5998a206457c57f4bf6747168eca1fbe9ec061cb1e19a5`.

The [panel script](../scripts/deg_ode_panel.py) selects using the registry
dictionary, geographic labels and person-years. Registration counts play
no role in eligibility. We apply the [earlier country exclusions](../scripts/deg_forecast.py)
and require population code 99, both sexes, 2008–2017, all sites excluding
C44 (cancer code 1), age codes 6–18 and positive exposure for every cell.
Each complete registry contributes 260 distinct sex-year-age cells. We
recomputed the earlier choice of one registry per country from the largest
exposure at ages 25–64 and verified its 12 identifiers. Removing these
from the 46 complete registries left the following areas.

| Country | Number | Additional catchments |
|---|---:|---|
| China | 7 | Qidong, Shanghai, Jiashan, Wuhan, Zhongshan, Nangang district of Harbin, Yanting |
| Colombia | 1 | Pasto |
| France | 9 | Calvados, Doubs, Haut-Rhin, Isère, Somme, Hérault, Manche, Vendée, Martinique |
| Germany | 3 | Hamburg, Bremen, Saarland |
| Italy | 3 | Trento, Syracuse, South Tyrol |
| Spain | 4 | Tarragona, Granada, Girona, La Rioja |
| Switzerland | 4 | Geneva, Valais, Ticino, Graubünden and Glarus together |
| Thailand | 3 | Khon Kaen, Songkhla, Lampang |

Review of the registry labels found no nested national or regional series
among the retained areas and their predecessors. The program checks the
entire expected mapping of identifiers to country codes. This checks named
catchments, without person-level deduplication or verification of historical
boundary changes. France includes Martinique according to the country code.

## Calibration and evaluation boundary

From the checkout root, run `python -m scripts.deg_external --download` once
if the archive is absent, then `python -m scripts.deg_ode_panel`. This
second command reads only calibration counts. Before parsing any case
column, it records the selection rules, registry labels, country assignments,
exclusions and source and code hashes in
[`eligibility.json`](../output/deg-study/ode-panel/eligibility.json). Repeating
the command reconstructs the same selection and rejects a conflicting
manifest. Data and generated records stay local.

The caller receives `registry ID → (label, table)` from `load()`. The ID is
a string, also the key into `COUNTRIES`. The table holds summed `cases` and
`py` by age code 6–17 (25–29 through 80–84). The second archive pass
parses case counts only on permitted rows and checks row metadata against
the first pass. After forecasts have been frozen by the calling study,
`load(evaluate=True)` adds code 18 (85+). The caller enforces that forecast
lock. The panel cannot identify the age distribution within 85+. The
[synthetic tests](../tests/test_deg_ode_panel.py) include malformed outcomes
at 85+ to verify that calibration is unaffected.

Use 100,000 times summed cases divided by summed person-years within each
registry and age group. Equal weight per catchment gives France and China
16 of 34 contributions. A useful sensitivity check averages registry errors
within each country before giving each of the eight countries equal weight.
If resampling for uncertainty, keep all observations and paired predictions
from the same country together. Eight clusters and nonrandom coverage limit
the precision and geographic generality of either comparison.
