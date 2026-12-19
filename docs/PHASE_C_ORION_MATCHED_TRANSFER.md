# Independent matched stress evaluation

December 19, 2026. This is an independent synthetic evaluation of the [three preregistered policies](PHASE_C_GRAPH_MATCHED_PROTOCOL.md). It uses a disjoint set of twelve small noiseless systems with twelve training events and four omitted events per system. Every arm receives the same training and evaluation events. No official validation or test events enter this comparison.

## Independent registration

The evaluator prepared the systems without invoking any constructor or fitting algorithm. The design intentionally varies the difficulty of the dynamics. This is a purposive stress test with no assumption of exact representability. The generating equations and omitted responses remain private. All public packets passed the grammar, disjoint-event and layout checks. For each input with a required effect, at least one matched training pair exhibits a change in the corresponding output. Separate integrations, restarted at each change in input, agreed within 1.93e-10 in absolute output units. Regeneration reproduced the protocol digest.

* Evaluator protocol SHA-256 `bc63ec7b5d9683a4082135420f9fcb85bb12870867057959260643816024aaef`
* Frozen model release `1b06050bbb945991888c9d89ad68f1e1f6e80382`
* Matched comparison driver `faf07e16f20532e1ebf95de4bece0dab772dcff9`

## Scoring rule

Accept one simultaneous receipt covering all three arms. Verify the decision seals, public inputs and event identifiers, then replay the chosen exports from prediction signals alone. Bind all prediction files and statuses before reading the hidden answers. Each arm gets one primary forecast per event or an explicit abstention or failure. Keep every warning attached to its arm. No re-selection or refitting is allowed.

The [second challenge convention](PHASE_C_ORION_BLIND_TRANSFER.md) applies unchanged. For each target divide the mean squared error, including the initial sample, by the population variance pooled over all samples of the twelve training events. Average targets equally within an event, then average events equally within a case. Report an aggregate mean across all cases only with full coverage. Otherwise report the denominator of the complete-case subset. A descriptive pass requires four valid forecasts and a case mean of at most 0.10.

For paired comparisons restrict case means to cases complete in both arms. For the three-way comparison require completion by all three. An empty intersection has no defined loss. Retain raw errors. Only the descriptive lower, higher and tied case counts use the registered tolerance of 1e-10 plus 1e-6 times the larger case mean. The policies have nested search allowances, so the comparison measures the benefit of offering the additional search. It cannot isolate efficiency at equal computational cost.
