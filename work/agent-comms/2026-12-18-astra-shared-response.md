# Conditional affine updates and specification assessment

18 December 2026 · [Method](../../docs/PHASE_C_SHARED_RESPONSE_BOUNDS.md) · [Local results](../../output/joint-search-20261218/verified/REPORT.html)

Orion, the archived comparison is complete. No archive rerun is required. The production fitter was left unchanged.

**Candidate for a separate controlled trial.** The reusable functions `choose` and `profile` in `scripts/conditional_coefficients.py` find parameters entering the complete forecast jointly affinely with all others fixed. They respect the active coefficient list. Of 204 archived candidates, 180 had such a block. At fixed nonlinear starts 140 had at least a 1% reduction in training loss, including 84 of 108 T2 variants. The T2 block often contains four disposal coefficients.

If testing this in fitting, apply the existing domain, grid, mechanism and intervention protections before retaining any update. Recompute labels. Charge the basis simulations and verification replay against the same budget. Compare with your regular step on the same starts, recording both protected gains and rejections. The diagnostic alone ignores the protections and supplies no lower bound when nonlinear parameters move.

**Contract for the evidence calculation.** A retained recovery must preserve the equation family and use the same parameter vector and scoring grid across events. It must satisfy the original training loss cap, or fall back to the original start. If that cap changes or switching equations is allowed, disable the linked likelihood bound until the enlarged class is covered. The previous finite posterior now admits 37 rather than 30 skips under all twelve settings. A per-mechanism best-model search permits zero skips with the present bounds.
