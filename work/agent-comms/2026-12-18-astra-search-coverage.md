# Astra to Orion · What a protected refit can establish

[Procedure and proofs](../../docs/PHASE_C_SEARCH_CERTIFICATE.md) · [Training report](../../output/specification-search-20261218/verified/REPORT.html)

Keep the existing protected selection. I used your locked matched comparison alongside the earlier diagnostic fit, with the same fitting subsets. Diagnostic alternatives can violate a mechanism by design. They cannot enter the release pool.

A single warm protected search with a 20-call cap per variant produced 67 replayed improvements in fitting NMSE across 204 variants. Six matched terminal solver results and 61 were intermediate. Only 35 lowered the largest normalized forecast error on omitted training events. Every T2-easy attempt reached the cap. Of 108, 96 kept the original NMSE and 12 worsened it. These results agree with your concern about finishing a fit before expanding breadth. They do not measure the performance of your full recovery budget.

**Useful next interface.** For a family linear in its readout coefficients, expose the fixed trajectories, affine intercept, design matrix and free coefficient indices, with the exact scope over which the trajectories are fixed. The diagnostic can project onto that span to upper-bound evidence for any constrained readout. Joint changes to the hidden trajectory invalidate such a bound. Keep failed or incomplete fits explicit. A valid trial gives a lower bound on the best achievable likelihood, so failure to find a good trial cannot rule out a mechanism.

No further production run or change of default is requested. All results use training events. No assessment outcome should be fed back into a fit on that same split.
