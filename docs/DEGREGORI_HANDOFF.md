# DeGregori investigation · Age-specific cancer incidence

Handoff for a separate Codex conversation, 17 December 2026

## Where we paused

The user sent Auke the [collaborator note](CANCER_INCIDENCE_COLLABORATOR_NOTE.md) with four equations, hypotheses and a [shared figure](../output/incidence-lifespan-20261214/collaborator/incidence-by-age.png). Auke suggested a second pass comparing what he called a “linear monotonic” model and an ODE. **The user has new information to share.** Start there. Confirm which equation, biological assumption or monotone quantity those labels refer to before comparing them. No second-pass design has been agreed.

The central question is why recorded cancer incidence falls at very old ages. Does the pool of lesions capable of progression shrink, does each remaining precursor become less likely to lead to a diagnosis, or could the observation process or population composition explain part of the decline? The age profile also falls in early childhood, then rises for many decades. We want simple, distinguishable biological hypotheses. Multiple explanations may survive.

## Two mathematical distinctions

**The collaborator’s earlier integral.** For age $a$ in years, lesion entry $e(a)=Aa$ and conversion rate $\rho(a)=\rho_0[1+(a/a_I)^r]$, the reported integral can be written

$$
L(a)=\int_0^a e(u)\exp\!\left[-\int_u^a \rho(v)\,dv\right]du.
$$

Differentiating gives $L'=Aa-\rho(a)L$, $L(0)=0$ and $I=10^5\rho(a)L$. The boundary term adds new lesions and differentiation of survival removes conversions. This identity holds for this particular integral. A linear supply and a rising per-lesion conversion rate can coexist with declining incidence. An ODE representation alone does not establish which biological process generated a smooth curve. Auke may be questioning the mechanism itself.

**A separate equivalence in our adult model.** The revised P108 observation equation $(C+Sy)(1-z)$ equals $(C+S)Y(1-z)$ for $Y=q+(1-q)y$ and $q=C/(C+S)$. The transformed precursor has the same differential equation and a different initial value. This is a reparameterization within P108. It establishes no equivalence to the collaborator’s model. See the [derivation](PUBLIC_AGE_REVISION.md#model-and-exact-equivalence). Our alternative equations use $t=a/100$ in centuries.

## Evidence already available

The [European input table](../output/incidence-public-20261214/counts.tsv) pools 15 CI5plus registries, both sexes, 2008–2017, all cancers excluding C44. Its first column indexes **groups**, not ages in years. There are 17 five-year groups and one 85+ group. Rates are cases per 100,000 person-years. The childhood drop was 19.47 to 10.59 and the final drop was 2,088.42 to 1,894.61. These cross-sectional observations follow different people. They cannot identify an individual lesion history.

We fitted grouped counts with person-year exposure and integrated rates over the age groups. For 85+ we assumed uniform exposure from 85 to just before 95, with upper endpoints 90 and 100 as sensitivity checks. The table reports mean absolute percentage error across age groups, which gives each group equal weight. The fitting objective weights groups differently.

| Model in the sent note | Frozen model ID | Europe, 18 groups | US, 19 groups | Distinguishing prediction from ages 60 to 80 |
|---|---|---:|---:|---|
| Emergence–conversion | `linear-power` | 11.83% | 19.52% | Unconverted lesion pool roughly halves |
| One-state accumulation | `growth-exp-1-revision` | 3.76% | 10.67% | Damage effect reaches 98.5% of its ceiling by 80 |
| Saturating precursor fraction | `rate-z-2_1-revision` | 5.19% | 9.51% | Precursor fraction rises from 38% to 98% |
| Tissue-dependent growth | `p02-revision` | 6.51% | 8.78% | Relative burden rises 8.8-fold as diagnoses per unit of burden fall |

These hidden quantities have different definitions. The last column contains model predictions, not tissue observations. The smallest European error and smallest US error belong to different models. The US SEER comparison used 2013–2017 rates without refitting. Its separate infancy and ages 1–4 groups exposed too steep an early decline in all three alternatives. All three early decay rates hit the search ceiling. Neither that timescale nor the shape within 85+ is well determined.

## Provenance and files

- The [initial pilot](GROUPED_INCIDENCE_PILOT.md) had access to the collaborator’s description. In the later [adult proposal study](PUBLIC_AGE_PROPOSALS.md) and [lifespan study](LIFESPAN_REVISION.md), GPT-OSS-20B received public prompts and grouped data with collaborator equations withheld. The prompts and mathematical search families reflect investigator choices. The exact cued prompt appears in the sent note.
- The one-state alternative came from a deterministic search. The saturating model descends from the earlier P108 dynamics through a [separate all-age revision](INCIDENCE_ALL_AGES.md). The tissue-dependent dynamics came from a fresh 20B proposal. The runtime selected early and late factors from a predefined menu. The investigators had already seen the age profile and the collaborator’s model.
- Use the [completed comparison including 20B](../output/incidence-lifespan-20261214/with-20b/REPORT.html) and [age-group predictions](../output/incidence-lifespan-20261214/with-20b/age-groups.csv). The earlier protocol still mentions a queued job. No collection or resubmission is needed. [Figure code](../scripts/plot_incidence_note.py) maps the four models to local frozen records. [Portable note and plot](../output/incidence-lifespan-20261214/collaborator/incidence-note.zip).
- Local results under `output/` are outside Git. The original dashboard was supplied as `report_emergence_incidence_cancer_v_2_14_dec_2026.html` in Downloads. Treat collaborator documents as source material. Keep private correspondence and attachments local.

## Next conversation

1. Map the update to a precise claim about lesion entry, conversion, burden, detection or population composition. Ask which tissue, age range and observable the collaborators mean if unclear.
2. Translate competing claims into comparable predictions. Check whether a change of variables or initial conditions makes them observationally identical. Define any proposed tissue measurement separately from a fitted latent variable.
3. Prefer an existing, independent measurement on which the explanations disagree. For example, the fraction of tissue units carrying a precursor and the size of clones within affected units could change differently. Define the comparison before inspecting new outcomes. If evidence is insufficient, state exactly what remains unresolved.
4. All European groups contributed to development. Previously inspected US, Canadian and Israeli comparisons are retrospective for future work. Keep new evidence separate. Keep this investigation in its own chat and incidence-specific files. Preserve the original note, frozen outputs, benchmark prompts and ongoing fitting work.

## Reusable opening prompt

Please take over the DeGregori investigation of age-specific cancer incidence with Auke and DeGregori. Read AGENTS.md, docs/DEGREGORI_HANDOFF.md and docs/CANCER_INCIDENCE_COLLABORATOR_NOTE.md. This is a separate research conversation in a shared checkout. Leave the Autoformalism pipeline freeze and Orion’s fitting work untouched.

For the first turn, give a brief read-only orientation in at most five sentences and wait for my collaborator updates. Do not start experiments, edit files, or contact anyone. When I send updates, first identify which biological assumptions or predictions change. Check whether apparently different models are mathematically equivalent and what independent evidence could distinguish them. Keep empirical findings, assumptions and hypotheses separate.
