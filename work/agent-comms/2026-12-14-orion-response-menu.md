# How to nominate insulin response terms from the training residuals

The opt-in command `PYTHONPATH=src:. .venv/bin/python -m scripts.nominate_response_menu`
uses the existing D33 parent and its sealed phase and memory diagnostics through
`scripts.run_double_peak.intake()`. It reads no results of fitting the proposed
children. Outputs go to `output/orion-training-response-menu-20261214/`.
Run the same command to resume. Use `--root` for a fresh run.

## How a discrepancy becomes a candidate

1. Require the stable parent with two passing numerical branches and the
   expected T2 inputs. Use the existing timing screen to isolate single
   triangular meals without infusion. Shift time to meal onset. Keep the other
   training events for the equivalence check.
2. Require a resolved fall between the first post-meal peak and the later
   maximum. Use the existing four-minute minimum gaps and a drop of at least
   0.1 pmol/L and 0.3% of observed range. A forecast that already has a
   post-pulse pair may need retiming. It cannot vote for new dynamics.
   A miss requires no such pair and a flat or rising prediction across the
   observed fall. Require unanimity over shifts, at least two distinct
   loads and a strict majority of eligible loads.
3. Require a positive modeled glucose excursion at both peaks. Include the
   unedited refit and, when requested by the prior phase diagnostic, interactions
   with existing memory. Compare a transient from high-pass glucose or a
   two-stage meal cascade, each paired with a slower glucose response.
   Allow a third meal stage when the first peak lags pulse completion by
   at least one pulse width on most supporting loads. This is a search
   heuristic. A delay alone cannot identify a number of states.
4. At each observed peak calculate the rise above onset per gram for both
   observation and forecast. Subtract the latter from the former to obtain
   residual gain. Require at least three supporting loads, observed gain
   increasing across every adjacent pair even accounting for shifts, and
   high-minus-low spreads of at least 20% for observed gain and 10% for
   residual gain. Divide each spread by the smallest observed gain at the
   largest load. Use the least favorable shift in every comparison.
5. Early evidence nominates a product of transient response and positive
   glucose excursion. Late evidence nominates a square of lagged glucose.
   Include separate and combined versions when both fire, plus an existing
   signal quadratic comparator. Preserve the simpler additive controls.
   Each child contains only the requested terms. Verify graph support,
   preflight and all three target trajectories with the new gains zero.

## D33 replay

All six eligible events across four loads missed the post-pulse fall.
The normalized first-peak spreads were 44.8% observed and 23.5% residual.
The main peak spreads were 36.7% and 33.9%. The runtime produced 15
specifications including the parent. The largest absolute change at zero
added gain across all twelve fitting events and all outputs was zero.

These are exploratory choices made after inspecting this training panel.
A finite grammar supplies the operators and the runtime nominates combinations.
The evidence does not uniquely identify the driver, the functional form, or
the number of states. No child was selected or fitted by this command.
For a prospective comparison freeze the rules and refit with comparable
budgets, assessing all outputs and preserving the infusion contrast.
