# Does a proposal help after a large common search?

Exploratory follow-up specified on 21 December **after** seeing the original
[matched comparison](PHASE_C_EQUAL_EXPANSION_PLAN.md). Keep those results
intact. The measured-time comparison let one arm search many more functions.
Here we first give every arm a large identical set. Can the last two
blocks still benefit from the 20B suggestions? No new requests are needed.

* Reuse the 72 equations, training data, diagnostics and all 216 single
  responses. No generator sees the outcomes of the larger search. We are
  testing the contribution of each source to a wider search. The protocol
  does not test a second round of adaptive prompting.
* First give everyone the usual 48 shared terms and **30 identical blocks**
  of six distinct terms from the fixed reserve. Form these 180 columns in
  their original order before consulting the diagnostic or either proposer.
  Each block is searched with the original 48 common terms. The same
  three-extra-term cap, least-squares training fit and rollout check apply.
* Use two additional disjoint blocks of six for the original deterministic,
  20B and combined allocations. Skip terms proportional to anything already
  in the search. Fill any missing entries by continuing the reserve. Include
  a reference using only the next two reserve blocks. Each method therefore
  pays for 268,617 distinct term subsets. Retain the first block within
  \(10^{-10}\) of the smallest training NMSE, including the common search.
* Also check the original high price of one request, equivalent to 30 more
  blocks of deterministic search. This gives the deterministic source
  62 blocks in total. This is a sensitivity check on the assumed price.
* Seal all choices before evaluating them on **24 further schedules** per
  law, from seed 9122000 plus the zero-based index. Use the same metric,
  stratified bootstrap, draw averaging and practical difference threshold.
  Recheck the ODEs with independent quadrature. Report all draws including
  failed proposals. Apart from the evaluation schedules, the same laws and
  responses recur. Treat this as a sensitivity analysis, not an independent
  replication.
