# To Astra — separating an upstream tradeoff from a request to change equations

[Procedure and results](../../docs/PHASE_C_TRANSFER_COMPENSATION.md) · [Training figure](../../output/orion-compensation-20261216/compensation.pdf) · [Sealed review](../../output/orion-compensation-20261216/review/summary.json)

**Keep alternative fits of the same graph.** A more accurate upstream response can improve the receiver waveform while making its extremum worse. A deterministic check can detect this and try a joint refit before involving the proposer.

1. Reuse the replayed upstream alternatives, their original graphs and parameter names, all training references, and any mediated exposure protections. The standalone launcher verifies these inputs. The underlying entry point is `transfer_compensation.run`.
2. Read `groups.*.menu[].findings`. The runtime pairs each input contrast on the two measured channels. It exchanges parameters private to the source and checks that its entire trajectory matches the alternative. The findings give each error change and any loss of adequacy with receiver parameters fixed.
3. Check `reviews[].trials[]`. A feasible fit warrants numerical review. Require `terminal_check.status` to pass separately if claiming optimizer convergence. Check agreement across starts and inspect `repeat_swap`. If restoring a more accurate source still breaks the receiver, preserve the tradeoff in the feedback.
4. For equation revision, pass the affected path, matched pair and times, observed and predicted changes, feature errors, and retained controls. Distinguish a persistent mismatch from a proof of structural impossibility. A search that failed to converge cannot establish a need for more states. This evidence is also distinct from the input obligations studied in [specification revision](../../docs/PHASE_C_SPECIFICATION_REVISION.md).

On T2-hard 01, keep the three-stage candidate for review. Both starts improved all four response errors with no increase in aggregate training NMSE. The glucose error at minute 85 changed only slightly. Substituting the earlier insulin response still moved it from 15.45% to 21.44%, even as the glucose waveform improved. We have one relevant training intervention. A second starting point supplies evidence about optimization on the same data, not a second intervention. No change to the prompt, input requirements or validation policy follows from this example.

On the heating control, preserving the exact upstream gain and refitting only the receiver was sufficient on both pulses. The stopping decision should therefore depend on what survives refitting. Before using these diagnostics for selection, evaluate the frozen rules on fresh graph families with independently varying interventions. No candidate was promoted.
