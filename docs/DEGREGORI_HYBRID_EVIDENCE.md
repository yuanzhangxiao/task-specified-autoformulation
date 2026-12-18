# What could link a mutant population to a new lesion?

In [Auke's model](CANCER_INCIDENCE_COLLABORATOR_NOTE.md), $e$ counts new lesions per person-year, $L$ counts unconverted lesions per person and $h$ is a conversion rate per lesion-year. The [cellular ODE](DEGREGORI_ODE.md) predicts fractions in a competing population. It has no variable for a distinct lesion, its size or the identity of its founding clone.

The original proposal replaces $Aa$ with **$\beta M(a)$**, where $M=1-p_0$ is the fraction of cells carrying at least one driver. It assumes a constant rate of lesion formation per unit of mutant burden. For instance, if each mutant cell in a pool of fixed size $N$ seeds distinct lesions at rate $b$, then $\beta=Nb$. A fitted $\beta$ cannot tell us $N$ and $b$ separately. The same burden can come from one large clone or many small ones.

## Competing hypotheses

Write $p_j$ for the fraction with exactly $j$ drivers below the terminal class, $Q_2=M-p_1$ and $u$ for the effective mutation transition rate per year. Apply these definitions within each selection schedule.

| Cellular signal | Biological interpretation of a proportional rate | What to measure independently |
|---|---|---|
| $M$, $p_1$ or $Q_2$ | Each member of the indicated class contributes opportunities for lesion formation. A conversion rate based on the same class assumes the surrounding field affects existing lesions. | Cell fractions, clone sizes and distinct new lesions in the same tissue. |
| $u p_0$ or $u p_1$ | First or second driver acquisitions seed lesions with a fixed yield. These are transition flows per pool member per year. | New mutations within traced lineages, establishment and timing relative to lesion appearance. |
| $[M'-u p_0]_+$ | Successful displacement of normal cells by mutants favors seeding or progression. Only positive net competitive expansion contributes. | Change in occupied area, local competition and lesion fate. |
| $Q_2/M$ for $M>0$ | Conversion depends on how advanced the mutant population is. | Driver co-occurrence **within lesions** and subsequent progression under comparable surveillance. |

The final ratio is a fraction of mutant **cells**. Using it for the fate of a typical **lesion** assumes that the tissue composition represents the lesions at risk. A large advanced clone can dominate the ratio even when few lesions are advanced.

## Human observations and experimental evidence

* **Initiation.** In [human familial adenomatous polyposis](https://www.nature.com/articles/s41586-025-09930-y), sequencing of 123 samples from six people suggested multiple founding lineages in 40% of benign and 28% of dysplastic polyps. Additional single-crypt analysis placed several distinct second APC hits after initiation of one polyp. This inherited condition illustrates the difficulty of mapping one acquired driver to one new lesion.
* **Progression.** In [Barrett's esophagus](https://www.nature.com/articles/s41467-022-29767-7), investigators detected loss of both functional TP53 copies in 30 of 40 people who developed adenocarcinoma and one of 40 who did not. Sampling included the diagnostic visit for cases. This is a genotype-specific association across visits. It cannot calibrate prospective conversion from the number of arbitrary drivers.
* **Selection.** In [mouse esophagus](https://www.nature.com/articles/s41467-022-33945-y), a mutant p53 background increased tumor size without increasing tumor number in one experiment. [Another mouse study](https://pubmed.ncbi.nlm.nih.gov/34646013/) found that competitive mutants in adjacent epithelium helped eliminate early tumors. The location and genotype of the competing cells can change the direction of the effect.
* **Lesion fate.** [CT surveillance of 306 small colorectal polyps](https://pubmed.ncbi.nlm.nih.gov/23746988/) found 22% grew, 50% remained stable and 28% shrank by the study's volume criteria. Shrinkage differs from conversion. If $L$ represents all such lesions, allowing regression or removal could matter. The current [comparison](DEGREGORI_HYBRID_PROMPT.md) deliberately retains conversion as the only exit.

These studies constrain interpretation. None estimates a universal link to pooled European cancer diagnoses after 80.

## Two ways to distinguish the equations

If $u$ is constant, $u p_1$ and $p_1$ give identical emergence curves after rescaling. If $u$ was constant only during adulthood, the lesion pools at the start of adulthood may still differ. More generally, $M'=u p_0+\text{net competitive change}$. Observing $M'$ alone cannot distinguish mutations from expansion of established clones.

With $L(0)=0$, no other losses and an independent count of newly appearing lesions, the balance equation gives $L(a)=\int_0^a[e(t)-j(t)]\,dt$ and $h(a)=j(a)/L(a)$ when $L>0$, where $j$ counts conversions per person-year. Diagnosis delays, cohort differences and changing surveillance can break this reconstruction. In the [randomized National Polyp Study](https://pubmed.ncbi.nlm.nih.gov/8446136/), exams at one and three years detected adenomas in 41.7% of patients versus 32.0% with an exam at three years alone. A useful discriminating cohort would track newly detected lesions per person-year and outcomes per existing lesion-year separately, including removals and survey timing.
