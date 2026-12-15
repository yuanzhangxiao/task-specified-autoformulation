# Why does cancer incidence fall at advanced ages?

**Does the pool of precursors shrink, or do fewer of them progress to diagnosed cancer?** Both explanations can reproduce the late decline in pooled incidence. They make very different predictions about what a biologist might observe in tissue.

## What we gave the model

We gave GPT-OSS-20B counts, person-years and rates by age from 15 European [CI5plus registries](https://ci5.iarc.who.int/ci5plus/) (2008–2017, both sexes, all cancers excluding C44). We withheld your equations. The full-lifespan prompt read as follows.

> Construct a mechanistic dynamical model explaining the age-dependent incidence of cancer. Consider the accumulation of molecular damage, the emergence of cancer precursors, and age-dependent changes in the tissue environment. Use all 18 grouped rates. Explain the fall from the first to the second age group, the subsequent rise and slowdown, and the fall in the final group. Before answering, check that your equations can produce both declines and the intervening rise. The last group has unknown age weights. For integration assume uniform person-time from 85 up to 95 years. Keep each text field brief. Give one model only.

We also ran a comparison omitting the second sentence.

## Your model as a differential equation

The integral in your equation counts lesions that have emerged but have yet to convert by age $a$. Call this pool $L(a)$.

$$
L(a)=\int_0^a e(u)\exp\!\left[-\int_u^a \rho(v)\,dv\right]du.
$$

Differentiating gives the equivalent ordinary differential equation. Each conversion removes one lesion from the pool and contributes one case to incidence.

$$
\frac{dL}{da}=e(a)-\rho(a)L(a),\qquad L(0)=0,\qquad I(a)=\rho(a)L(a).
$$

With $e(a)=Aa$ and $\rho(a)=\rho_0[1+(a/a_I)^r]$, the conversion rate per lesion rises with age. Incidence can still fall if the pool shrinks fast enough.

## Three alternative hypotheses

An algorithm generated the one-state model. GPT-OSS-20B proposed saturation in an earlier adult study and tissue-dependent growth with the prompt above. For all three, the algorithm added an early contribution that fades after birth and weakened the adult contribution with age. Both options came from a predefined set.

| Model | Biological hypothesis | Europe, fitted | US, all ages | US, 25–84 |
|---|---|---:|---:|---:|
| Your emergence–conversion model | Conversion depletes the available lesion pool. | 11.83% | 19.52% | **6.45%** |
| One-state accumulation | Damage keeps accumulating, but its effect on incidence saturates. | **3.76%** | 10.67% | 8.20% |
| Saturating precursor fraction | The precursor fraction approaches a ceiling as tissue protection wanes. | 5.19% | 9.51% | 8.66% |
| Tissue-dependent growth | Tissue conditions modulate precursor growth. Burden can rise while diagnosed cases per precursor fall. | 6.51% | **8.78%** | 7.21% |

We fitted all four models across all European ages, then applied them to [US SEER rates](https://seer.cancer.gov/archive/csr/1975_2017/browse_csr.php?pageSEL=sect_02_table.07&sectionSEL=2#table2) without refitting. Errors are mean absolute percentage errors, weighting age groups equally. Your model performed best at US ages 25–84.

## What might distinguish them?

From age 60 to 80, your fitted model predicts that the lesion pool **roughly halves**. The saturation model predicts a **2.6-fold rise** in precursor fraction, and the tissue-dependent model predicts an **8.8-fold rise** in relative burden. These are predictions for different hidden quantities. Pooled incidence alone cannot tell us which corresponds to real lesions.

**Within one tissue, which precursor marker could track lesions capable of progression, and does it become more or less common between 60 and 80?**
