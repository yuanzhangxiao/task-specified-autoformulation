# Does asking for competing explanations help?

24 December 2026. Exploratory development protocol. The earlier paired
answers and development scores are known. Record this comparison before
querying new conditions. Keep the research freeze and prior scores intact.
No test outcomes. Study the same seven public text and role combinations.
The numerical cohort is for assessment. Neither the proposal rule nor the
scoring rule sees a task name.

## Allocation

Each block is a public role, seed and decoding mode. Use both previous
decoding settings and the same Qwen checkpoint, temperature and structure.
The prospective comparison uses seeds 102 through 105. For seeds 100 and
101 reuse the prior competing replies exactly, including length failures.
Report this historical comparison separately and also pool all six seeds
with their provenance. Alternate request order within each batch.

1. **Competing.** Reproduce the original request for two competing
   explanations with at least one different prediction.
2. **Two.** Remove “competing” and the instruction to seek a different
   prediction. Keep both slots, the same schema, stimulus tests, seed and
   4,096-token cap. This isolates the package of instructions.
3. **Independent.** Request one explanation in each of two independent
   contexts. Divide 4,096 generated tokens equally, using the block seed
   and that seed plus 10,000. Two contexts have higher input cost and a
   tighter per-answer cap. Report those costs and completion rates. For a
   cap sensitivity check also pair the first explanations from distinct
   seeds of condition 2 in every ordered combination within role and mode.
   This last analysis has no new calls and concerns marginal diversity.

Primary comparison is 1 versus 2 on the new blocks, paired by role, seed
and mode. Keep mode details, complete-answer denominators and invalid
attempts. Count a pair as distinct when both sets of compatible equation
families are nonempty and their intersection is empty. Report both
individually compatible hypotheses and the number of unique admissible
predictions. Also check whether the submitted fields explicitly disagree
on at least one specified prediction, ignoring unknowns. That measures
diversity even when the library cannot implement the predictions.
Report paired wins, ties and losses and differences by role. Related
questions and seeds are not independent benchmark samples. This is a
small diagnostic, with no formal claims of superiority.

## Fitted comparison

Use the four previously supplied families with the same fit, graph and
measurement rules for every arm. Count where a distinction reaches a
measurement and exactly one side matches at 0.05 training SD. Report
unique comparisons per graph separately from proposal counts. Separately
ask what the two slots provide when just one adequate equation is useful.
Compare the best compatible training candidate among either slot to the
first slot alone. Reuse existing fits. Count unavailable, inconclusive and
failed opportunities. Carry any training choice to development validation
unchanged. A miss within the supplied library is not a verdict on the
physical hypothesis. The role, calling protocol and matching rule are the
same across tasks. The previously examined validation release cannot serve
as an independent new benchmark.
