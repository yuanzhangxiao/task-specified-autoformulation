# What does the pairing contribute for exactly the same candidates?

Supplement to the [matched prompt comparison](PHASE_C_HYPOTHESIS_EXPANSION_PAIRS.md)
on 24 December 2026. This is a secondary descriptive check. The original
comparison remains primary. Define this check while waiting for the new
requests, before examining any new answers.

Hold the individual candidates fixed, including the relative frequencies
of the different proposed responses. Reassign the second slots among
the *complete* new responses for the same public role, decoding mode and
instruction. Also repeat on just those seeds completed in both of the
joint requests. Retain all unmodified answers in the primary analysis,
including incomplete blocks. Do not count the artificial pairs as new
samples, measurements or fits.

In a group with $n$ pairs, let $W_{ij}$ be 1 if the first slot of
reply $i$ and the second slot of reply $j$ satisfy the criterion. Compute
separate matrices for explicit disagreement, disjoint nonempty sets
in the original library and disjoint nonempty sets among all feasible
[response types](PHASE_C_HYPOTHESIS_EXPANSION_CERTIFICATE.md).

| Pairing | Number that satisfy the criterion |
|---|---|
| Actual | $\sum_i W_{ii}$ |
| Random permutation, expected count | $\sum_{ij}W_{ij}/n$ |
| Best attainable by pairing | $\max_\pi\sum_i W_{i,\pi(i)}$ |

Every second slot appears exactly once under any permutation, and each
has probability $1/n$ of being assigned to any particular first slot
under a uniform permutation. This gives the middle row by linearity of
expectation, including the original assignment. The last row is a linear
assignment problem, solvable in $O(n^3)$ time after constructing the
matrix. Sum the three counts over groups. A singleton contributes the
same to all three. The implementation reports how many pairs were
actually movable. Tests compare these calculations to exhaustive
enumeration on a small example.

The difference from random pairing measures how complementary the
answers in a given response were, conditional on the generated pool.
The gap to the best pairing measures the room for reusing the same
ideas. There is no assumption that the two slots are exchangeable in
the model's generation process. This is not a significance test and the
assignment procedure has no access to experimental outcomes. A candidate
can be repeated across seeds, and an advantageous numerical pairing
need not describe distinct biological mechanisms.
