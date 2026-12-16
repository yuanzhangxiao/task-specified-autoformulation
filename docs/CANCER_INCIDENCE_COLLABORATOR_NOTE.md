# Why does cancer incidence fall at advanced ages?

**Does the pool of precursors shrink, or does each precursor become less likely to lead to a diagnosis?** Four models reproduce the late decline in recorded incidence. They make different predictions about what we might see in tissue.

## What we gave the model

GPT-OSS-20B received counts, person-years and rates by age from 15 European [CI5plus registries](https://ci5.iarc.who.int/ci5plus/) (2008–2017, both sexes, all cancers excluding C44). We withheld your equations and used this public prompt.

> Construct a mechanistic dynamical model explaining the age-dependent incidence of cancer. Consider the accumulation of molecular damage, the emergence of cancer precursors, and age-dependent changes in the tissue environment. Use all 18 grouped rates. Explain the fall from the first to the second age group, the subsequent rise and slowdown, and the fall in the final group. Before answering, check that your equations can produce both declines and the intervening rise. The last group has unknown age weights. For integration assume uniform person-time from 85 up to 95 years. Keep each text field brief. Give one model only.

We also ran a comparison omitting the second sentence. We fitted the models in Europe and compared them with [US SEER observations, 2013–2017](https://seer.cancer.gov/archive/csr/1975_2017/browse_csr.php?pageSEL=sect_02_table.07&sectionSEL=2#table2) without refitting.

## Your emergence–conversion model

Your integral gives the expected number of unconverted lesions per person at age $a$ in years.

$$
L(a)=\int_0^a e(u)\exp\!\left[-\int_u^a \rho(v)\,dv\right]du.
$$

Differentiating gives an equivalent ODE. New lesions enter at rate $e(a)=Aa$. Each converts at rate $\rho(a)=\rho_0[1+(a/a_I)^r]$. We report incidence $I$ in cases per 100,000 person-years throughout.

$$
\frac{dL}{da}=Aa-\rho(a)L,\qquad L(0)=0.
$$

$$
\boxed{I(a)=100{,}000\,\rho(a)L(a)}
$$

Each conversion produces a case and removes a lesion. Incidence can fall even as conversion per lesion rises.

**Did refitting help?** At ages 25–84 we reproduced your coefficients to the reported precision and predicted 1,908 cases per 100,000 person-years at 85+, versus 1,895 observed. Fitting all ages reduced mean absolute percentage error across US age groups from 21.70% to 19.52%. In Europe, the fit to case counts improved while the average percentage error across age groups increased. Groups with more cases carry more weight in the count fit.

| European calibration | $A$ (yr⁻²) | $\rho_0$ (yr⁻¹) | $a_I$ (years) | $r$ |
|---|---:|---:|---:|---:|
| Your report, 25–84 | 0.000172 | 0.0085 | 45.3 | 5.45 |
| Our refit, 25–84 | 0.00017153 | 0.008538 | 45.34 | 5.447 |
| Our refit, all ages | 0.00017037 | 0.009616 | 46.98 | 5.676 |

## Three alternative hypotheses

Here $t=a/100$ is age in centuries. Dots denote derivatives with respect to $t$. Each model has its own hidden variables. The equations show rounded coefficients.

### 1. One-state accumulation

The algorithm generated this model from a family of one-state equations.

$$
\dot x=0.00777+10.851x,\qquad x(0)=0.
$$

$$
\boxed{I(t)=7.097+30.837e^{-50t}+3986.46(1-e^{-x})e^{-0.793t}}
$$

| Component | Possible hypothesis |
|---|---|
| $7.097$ | A small background incidence persists at every age. |
| $30.837e^{-50t}$ | An early-life susceptibility diminishes with age. |
| $0.00777+10.851x$ | Damage accumulates, and existing damage accelerates further accumulation. |
| $1-e^{-x}$ | Additional damage has progressively less effect on incidence as the response approaches a ceiling. |
| $e^{-0.793t}$ | Accumulated damage becomes less likely to lead to a diagnosed cancer with age. |

### 2. Saturating precursor fraction

GPT-OSS-20B proposed the precursor dynamics in an earlier study of adult incidence. Here $y$ is the fraction of susceptible units that have become precursors.

$$
\begin{aligned}
\dot x &= 0.20185+10.79277x,\\
\dot y &= 0.42362x(1-y),\\
\dot z &=-24.50965z,\qquad (x,y,z)(0)=(0,0,1).
\end{aligned}
$$

$$
\boxed{I(t)=11.299+21.267e^{-50t}+4150.23\,y(1-z)^2e^{-0.842t}}
$$

| Component | Possible hypothesis |
|---|---|
| $11.299+21.267e^{-50t}$ | Background incidence and a short-lived early contribution coexist. |
| $0.20185+10.79277x$ | Damage accumulates at an accelerating rate. |
| $0.42362x(1-y)$ | Damage drives precursor formation, which slows as the remaining susceptible fraction $1-y$ shrinks. |
| $\dot z=-24.50965z$ and $(1-z)^2$ | If $z$ represents tissue protection, its early loss allows more precursors to contribute to incidence. |
| $y\,e^{-0.842t}$ | The precursor fraction can remain high while fewer cases arise per precursor. |

### 3. Tissue-dependent growth

GPT-OSS-20B proposed these dynamics in response to the prompt above. Here $y$ measures relative precursor burden and can exceed one.

$$
\begin{aligned}
\dot x &= 22.79567-0.001012x,\\
\dot y &= y[2.63869xz-1.77170(1-z)],\\
\dot z &=-1.77170z,\qquad (x,y,z)(0)=(0,0.01,1).
\end{aligned}
$$

$$
\boxed{I(t)=22.120e^{-50t}+1076.33\,y\,e^{-4.774t^4}}
$$

| Component | Possible hypothesis |
|---|---|
| $22.120e^{-50t}$ | An early-life contribution fades after birth. |
| $22.79567-0.001012x$ | A steady source of damage coexists with very slow removal. |
| $2.63869xz$ | Damage promotes precursor growth when the tissue environment supports it. |
| $\dot z=-1.77170z$ and $-1.77170(1-z)$ | As tissue support wanes, the loss rate per precursor increases. |
| $y\,e^{-4.774t^4}$ | Diagnoses per unit of precursor burden fall especially steeply at older ages, even while burden grows. |

## How closely do the curves match the observations?

![Four fitted incidence curves with European and US observations, including enlarged views of childhood and late life](../output/incidence-lifespan-20261214/collaborator/incidence-by-age.png)

All four curves use the full European age range. Lines connect predicted age-group averages. The points show recorded rates. We assumed uniform person-time at ages 85–94 for the 85+ group. The US data separate infancy from ages 1–4, revealing that all three alternatives predict too sharp an early decline.

For the three alternatives, the algorithm chose the early and late factors from a predefined set. All three early decay rates reached the maximum allowed value of 50 per century. The precise speed of that decline remains uncertain.

## What might distinguish them?

Each model suggests a different tissue measurement. The following predictions compare **age 60 with age 80** using the all-age fits.

- **Emergence–conversion.** The unconverted lesion pool roughly halves. Counting lesions still capable of progression could test whether conversion depletes that pool.
- **One-state accumulation.** The effect of damage reaches 98.5% of its ceiling by 80. A damage marker could keep rising after incidence levels off.
- **Saturating precursor fraction.** The precursor fraction rises from 38% to 98%. Counting tissue units with a precursor could test whether nearly all susceptible units are occupied.
- **Tissue-dependent growth.** Relative burden rises 8.8-fold while diagnoses per unit of burden fall by 74%. Larger clones could explain increasing burden even if precursor prevalence levels off.

These hidden quantities have different meanings and scales. The pooled data compare different people at different ages and cannot identify the mechanism by themselves. **Which tissue has measurements of both precursor prevalence and clone size across these ages?**
