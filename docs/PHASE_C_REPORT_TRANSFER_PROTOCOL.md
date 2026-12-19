# Prospective replication of the specification reporting rule

19 December 2026. Registered after the [24-packet diagnostic](PHASE_C_ORION_SPECIFICATION_TRANSFER.md) and before the release of the next public cases. The independent evaluator has shared a commitment to 32 Gaussian packets and the aggregate design. Opposite-truth observational twins are among them. The systems, schedules, observations and labels remain undisclosed at registration. The study tests scientific **reporting**, with all model selection, predictive probabilities and statistical challenges locked at [research freeze 3](PHASE_C_FINAL_TRANSFER_PROTOCOL.md).

* Evaluator commitment `23aa4b5afcc1deedcea1af4f235eac62cf51e13da604ad91885f086b8d91e49e`
* Reporting driver identity `980dce51179ee3403875b51ec345e3b56b58a48ed16ccce461f4aef7f87d62f1`
* [Submission](../scripts/graph_release/report_transfer.py) · [Reporting](../scripts/graph_release/disclosure.py) · [Conditional risk](../scripts/graph_release/risk.py)

## Fixed rule

Apply the previous submission procedure to each packet independently with its registered method. Keep all original fields. Issue a guarded point probability of the named prohibition only if the Gaussian model roster represents both sides and the specified input is outside the exact affine span of other same-role signals over that packet. Include the intercept. The latter check uses only known inputs, with exact rank over the supplied floating-point values. For unavailable comparisons return null, an explicit reason and [0, 1]. Otherwise preserve the named probability and original alias-and-reserve endpoints. These intervals express model sensitivity. Never label them as calibrated confidence limits.

Do not pool packets, identify twins across packets, tune thresholds, use the conditional design risk as a selection rule, or modify the graph challenge decision. In particular, forecast or fit failure cannot by itself overturn a prohibition. Report the unmodified and guarded fields side by side for independent scoring.

## Evaluation

Report coverage, Brier loss on stated and common cases, all-case loss with missing values completed by 0.5, and best and worst completions. A neutral completion minimizes worst Brier regret over [0, 1]. It contributes 0.25 to the realized loss for either truth. Separately evaluate interval widths, midpoint scores, possible losses, exact paired consistency and challenge counts on all systems. The primary comparison is **all-case Brier loss of the interval midpoints**, with the proportion withheld beside it. No response is a positive identification solely by virtue of withholding. For paired identical inputs and opposite truth, every common point probability has average Brier loss at least 0.25. A midpoint of 0.5 attains the bound. These deliberately constructed cases do not estimate prevalence in scientific use.

```bash
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.graph_release.report_transfer --identity
python -u -m scripts.graph_release.report_transfer --root output/graph-freeze-20261219/blind-spec-2 --challenge output/orion-freeze-20261219/blind-spec-2 --workers 3 --sha256 23aa4b5afcc1deedcea1af4f235eac62cf51e13da604ad91885f086b8d91e49e
```
