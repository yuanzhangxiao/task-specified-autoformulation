# Why does cancer incidence fall at advanced ages?

**Does the precursor pool shrink, or does the chance of diagnosis per precursor fall?** The incidence curve alone allows both explanations.

## What we gave the model

GPT-OSS-20B received counts, person-years and rates by age from 15 European [CI5plus registries](https://ci5.iarc.who.int/ci5plus/) (2008–2017, both sexes, all cancers excluding C44). We withheld your equations and used this public prompt.

> Construct a mechanistic dynamical model explaining the age-dependent incidence of cancer. Consider the accumulation of molecular damage, the emergence of cancer precursors, and age-dependent changes in the tissue environment. Use all 18 grouped rates. Explain the fall from the first to the second age group, the subsequent rise and slowdown, and the fall in the final group. Before answering, check that your equations can produce both declines and the intervening rise. The last group has unknown age weights. For integration assume uniform person-time from 85 up to 95 years. Keep each text field brief. Give one model only.

We also ran a comparison omitting the second sentence.

## Your emergence–conversion model

Your integral gives the expected number of unconverted lesions per person at age $a$ in years.

$$
L(a)=\int_0^a e(u)\exp\!\left[-\int_u^a \rho(v)\,dv\right]du.
$$

Differentiating gives the equivalent ordinary differential equation, with emergence $e(a)=Aa$ and conversion rate per lesion $\rho(a)=\rho_0[1+(a/a_I)^r]$.

$$
\frac{dL}{da}=e(a)-\rho(a)L(a),\qquad L(0)=0,\qquad I(a)=\rho(a)L(a).
$$

### Did refitting improve accuracy?

**At ages 25–84 we reproduced your fit** to the reported precision, including the held-out 85+ prediction of 1,908 cases per 100,000 person-years versus 1,895 observed.

| European calibration | $A$ (yr⁻²) | $\rho_0$ (yr⁻¹) | $a_I$ (years) | $r$ |
|---|---:|---:|---:|---:|
| Your report, 25–84 | 0.000172 | 0.0085 | 45.3 | 5.45 |
| Our refit, 25–84 | 0.00017153 | 0.008538 | 45.34 | 5.447 |
| Our refit, all ages | 0.00017037 | 0.009616 | 46.98 | 5.676 |

**Fitting all ages improved US predictions.** Mean absolute percentage error fell from 21.70% to 19.52% overall and from 7.93% to 6.45% at ages 25–84. Across all European ages, percentage error rose from 10.39% to 11.83% even though Poisson deviance fell from 43,461 to 42,321. The Poisson fit gives more weight to groups with more cases.

## Equations and biological hypotheses

The algorithm generated the one-state model. GPT-OSS-20B proposed saturation in an earlier adult study and tissue-dependent growth with the prompt above. For all three alternatives, the algorithm selected an early contribution that fades after birth ($Pe^{-ht}$) and an age-dependent reduction in adult incidence ($e^{-kt}$ or $e^{-kt^4}$) from a predefined set. Their biological origins remain open.

In the alternatives, $t=a/100$ and dots denote derivatives with respect to $t$. Each row has its own coefficients. $B$ is a constant background rate and $S$ sets the scale of the adult contribution.

| Model | Model equations | Which terms express the hypothesis? |
|---|---|---|
| Emergence–conversion | $dL/da=Aa-\rho(a)L$<br>$\rho(a)=\rho_0[1+(a/a_I)^r]$<br>$L(0)=0$, $I=\rho(a)L$ | $Aa$ supplies new lesions. The same $\rho L$ that generates cases depletes the pool. Incidence can fall even as conversion per lesion rises. |
| One-state accumulation | $\dot x=\alpha+\beta x$, $x(0)=0$<br>$I=B+Pe^{-ht}+S(1-e^{-x})e^{-kt}$ | $\alpha$ supplies damage and $\beta x$ amplifies it. The factor $1-e^{-x}$ approaches a ceiling, so more damage has progressively less effect on incidence. |
| Saturating precursor fraction | $\dot x=\alpha+\beta x$<br>$\dot y=\gamma x(1-y)$<br>$\dot z=-\delta z$<br>$(x,y,z)(0)=(0,0,1)$<br>$I=B+Pe^{-ht}+Sy(1-z)^2e^{-kt}$ | Damage $x$ raises the precursor fraction $y$ until $1-y$ approaches zero. If $z$ represents tissue protection, $(1-z)^2$ increases as protection wanes. Incidence can fall while $y$ stays high. |
| Tissue-dependent growth | $\dot x=\alpha-\beta x$<br>$\dot y=y[\gamma xz-\delta(1-z)]$<br>$\dot z=-\delta z$<br>$(x,y,z)(0)=(0,0.01,1)$<br>$I=Pe^{-ht}+Sy e^{-kt^4}$ | Damage $x$ accumulates with loss $\beta x$. Tissue support $z$ promotes precursor growth through $\gamma xz$. As $z$ falls, the loss term $\delta(1-z)$ grows. The factor $e^{-kt^4}$ allows fewer diagnoses per unit of burden $y$. |

## How well did the European fits predict US incidence?

We compared predictions with [US SEER rates, 2013–2017](https://seer.cancer.gov/archive/csr/1975_2017/browse_csr.php?pageSEL=sect_02_table.07&sectionSEL=2#table2) without refitting. Mean absolute percentage error weights age groups equally (18 in Europe, 19 in the US). We assumed uniform exposure at ages 85–94 for the 85+ group.

| Model | European ages fitted | Europe, all ages | US, all ages | US, 25–84 |
|---|---|---:|---:|---:|
| Emergence–conversion | 25–84 | 10.39% | 21.70% | 7.93% |
| Emergence–conversion | All | 11.83% | 19.52% | **6.45%** |
| One-state accumulation | All | **3.76%** | 10.67% | 8.20% |
| Saturating precursor fraction | All | 5.19% | 9.51% | 8.66% |
| Tissue-dependent growth | All | 6.51% | **8.78%** | 7.21% |

## What might distinguish them?

Between ages 60 and 80, the all-age fit of your model predicts that the lesion pool **roughly halves**. The saturation model predicts a **2.6-fold rise** in precursor fraction, and the tissue-dependent model predicts an **8.8-fold rise** in relative burden. These are different hidden quantities. Pooled incidence alone cannot tell us which corresponds to real lesions.

**Within one tissue, which precursor marker could track lesions capable of progression, and does it become more or less common between 60 and 80?**
