# Secondary check on inference time

Added on 21 December after the first two 20B batches had arrived. At that
point no forecasts on the new schedules had been scored. The first 48
individual request times had a median of 6.68 seconds. The
[prespecified comparison](PHASE_C_EQUAL_EXPANSION_PLAN.md) remains primary.

One request can cost appreciably more time than searching thirty additional
blocks. To test this sensitivity, give every method the same two-block
training search plus one allowance **in seconds**. For each paired draw
the allowance is that call's recorded elapsed time, excluding cluster
queueing, serving startup, data transfer and teardown. The 20B and combined
policies use this allowance for their one shared proposal. The deterministic
alternative can spend the same number of seconds on a local CPU with BLAS
limited to one thread. Unavailable timing grants zero additional work.
This tests an opportunity cost at the measured inference speed. It does
not equate FLOPs, dollars or energy between devices.

Measure the deterministic search in successive batches of eight more blocks,
continuing the existing deterministic stream with exactly the same order,
maximum three-term support, fitting, tie and training rules. Include the
time to generate and filter columns, calculate the response matrix, solve
and replay each batch. Charge process CPU seconds for the local work,
including each repeated calculation of the common library. Cache prefix
results once per equation, up to 24 batches of eight. The common two-block
search already has a matched fit budget. The extra clock covers only
the work beyond that search. Do not pool across blocks.

Record and seal the timings and training fits before looking at any forecast
scores. At each allowance, count only the longest **complete prefix** that
fits. Extra profiling work beyond the allowance cannot enter selection.
Choose using the sealed training errors of that prefix and the original
two blocks. Give no extra proposals or unused time to another case.
Include all equations and draws. Report time used and left unused, the
number of blocks, cases reaching the cap, and paired forecast differences.
The same training computation can be replayed from the timing ledger.
New timing measurements on other hardware will define a different
sensitivity check. There is no clock-dependent production selection rule.
