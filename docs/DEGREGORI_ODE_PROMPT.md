# Investigator proposal for Autoformalism · deterministic ODEs

The investigator acting as the proposer is Codex. Use only the specified training observations. Instantiate each proposed family in Autoformalism's restricted Formula grammar with explicit differential states, algebraic readouts, initial conditions, public inputs and shared, bounded parameters. Keep the cancer task separate from all benchmark prompts. Do not call a remote model.

## Question

Can the rate of newly registered primary cancers peak and decline after 80 while the total mutant cell fraction continues to rise, without adding late suppression of mutation, growth, detection or progression? Seek the smallest empirically credible link between cell competition and diagnosis. Treat a driver as a heritable fitness change. Never equate a cell, an independent clone, a tissue unit, a person or a new registration.

## Constraints on the ODE

* A. Represent competition between normal and mutant cells explicitly. Selection per driver may depend on tissue age. Compare constant with changing selection. Supply the timing of environmental change as an intervention.
* B. Preserve early expansion during tissue growth, subsequent suppression and late resurgence where the input favors it.
* C. Preserve the coordination of the expansion times of cells with one, two, three and at least four drivers, and the contrasting timing under constant advantage.
* D. Predict the response to changing capacity, mutation probability and division time, including when a threshold is never reached. Treat disappearance of a single founder as a probability observable if modeling it. A smooth trajectory of a mean cannot be a random extinction time.
* E. Check whether shifting the tissue schedule by 20 years shifts expansion. Distinguish a timing response from deriving the schedule from organismal lifespan.

Fit the mean within-pool fractions with at least 1, 2, 3 and 4 drivers from birth to 100. Inputs are deterministic division and selection schedules derived from the published weekly rules. No simulated measurement after birth is a forcing. Conserve fractions, ensure inward rates at zero, and separate selection among existing cells from mutation. Include a conventional competition baseline. For finite pools, test how co-occurrence of competing classes varies with driver distance, cell numbers or mutation supply relative to demographic noise. Use the same coefficients across conditions. Avoid fitting the biology to incidence.

## Observation and adjudication

With cellular dynamics fixed, test a direct rate proportional to all mutant cells, a previous intermediate-stage model as a control, continuous contributions including advanced cells, and an explicit probability of still being able to produce a first event per tissue unit. Consider opportunities for interaction with normal tissue. No externally imposed late switch or age attenuation. Test whether varying environmental timing across contributing tissues or people is needed. Minimize the number of assumptions as well as fitted coefficients. Identify exact changes of variables and reasons that similar age curves may imply different biology.

Fit European registered primary counts with age-specific person-years, both sexes, 2008–2017, CI5plus all sites excluding C44. Group annual rates and report sensitivity for the open 85+ interval. Treat Europe as retrospective. Use separate geographical outcomes to assess the locked rules. Include a carry-forward comparator. Distinguish absolute transfer from recalibrating a rule using only local ages through 84. Test whether the total mutant fraction actually rises when the fitted rate falls.

Review longitudinal measurements in tissue-specific cohorts. Ask whether the observed assay measures the proposed state, whether the same mutations are in the same lineage, whether progression was observed and whether future observations entered the inference. Do not convert blood variant frequencies, retrospective AML case fractions or simulated driver classes to all-cancer rates without an observation model. State which bridges already have precedents and what evidence could discriminate them. Make no claim of novelty from a numerical fit.

## First revision using training residuals

The initial 18 proposals compared six exchanges at three driver caps. The fitted supply-dependent model predicted the first mutant rise too early and the later classes too late in some training conditions, especially with weaker selection. Preserve the basic conservation law. Also test a dependence of the distance penalty on the strength of positive selection, on a nonlinear function of driver separation, or on the diversity of the competing populations. These are closures for missing within-pool correlations. They are not observed biochemical laws. Retain the original proposals as controls, apply the same selection rule to the expanded set and keep challenge outcomes sealed.
