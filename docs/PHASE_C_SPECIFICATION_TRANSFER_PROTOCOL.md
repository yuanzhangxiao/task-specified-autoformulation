# Independent specification transfer

19 December 2026. The evaluator registered the [research freeze](PHASE_C_FINAL_TRANSFER_PROTOCOL.md) at `4e994af9`, then independently prepared 24 training packets and sealed the answers. The workflow is unchanged. The [driver](../scripts/graph_release/statement_transfer.py) reads only the public statements and training files. The protocol hash is `9ca8f1cef848781631f411caa8d2603f8d30f59daf5269d6c05bf0616f87e7c0`.

Every packet has one named prohibition. The primary outcome is a recommendation to review the prohibition. A numerical abstention alone never counts. Keep all 24 in the denominator. Each packet uses the predetermined split of 16 fitting events and 16 assessment events. Before fitting, the registry assigns either independent Gaussian marginal contrasts (16 cases) or disjoint whole-pair signs (8 cases) with error level 0.025 per packet. The paired cases receive a marginal scale for normalization only. No choice between tests after inspecting results. The error bound covers joint queries inside one packet. It does not cover the entire 24-packet panel.

For independent Gaussian packets, release the probability of the **ban** within the named roster when there is evidence on both sides of the comparison, the prior probability, log Bayes factor and an interval allowing the reserve and exact signal aliases. Keep one-sided banks and unavailable values visible. Never turn a paired-test p-value into a posterior. The evaluator scores after receiving the complete sealed JSON. No substitutions, retries after scoring or official benchmark outcomes.

```bash
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -u -m scripts.graph_release.statement_transfer --root output/graph-freeze-20261219/blind-spec-1 --challenge output/orion-freeze-20261219/blind-spec-1 --workers 3 --sha256 9ca8f1cef848781631f411caa8d2603f8d30f59daf5269d6c05bf0616f87e7c0
```
