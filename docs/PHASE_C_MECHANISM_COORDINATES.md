# Is the sign a physical requirement or a coordinate choice?

27 December 2026 · [Study](PHASE_C_MECHANISM_SCOPE_RESULTS.md) · [Algorithm](../scripts/mechanism_scope/orientation.py) · [Tests](../tests/test_mechanism_scope_orientation.py)

This is a diagnostic run after both decisions and the blinded review. It can flag a question that requires a physical interpretation. It never changes grades, proposals, fitted parameters, or forecasts.

## An example from the nine systems

Consider the selected binocular rivalry model. Each measured percept should weaken under its own sustained activity, and the two percepts should inhibit each other. Let \(Y\) denote the left percept and \(Z\) one of its fitted internal coordinates. With coefficients rounded, the equations include

\[
\dot Y=-1.119Y+0.02525Z+\cdots,\qquad
\dot Z=-4.228Y-0.04474Z+\cdots .
\]

The effect of \(Z\) on \(Y\) is positive. However, holding the other signals fixed, the change in this delayed contribution to \(\dot Y(t)\) from a small positive perturbation \(\delta Y(s)\) at earlier times is

\[
 -(0.02525)(4.228)\int_0^t e^{-0.04474(t-s)}\delta Y(s)\,ds .
\]

This is negative. A decrease in support implements self-weakening. Now take \(W=-Z\). Higher \(Y\) increases \(W\), and \(W\) inhibits \(Y\). The measured trajectories agree exactly when the equation and initial state are transformed together. This observation concerns a particular feedback contribution. The total response of a coupled system can include other paths.

The direct reader required an inhibitory return from the hidden coordinate on the left side. The two-question reader prohibited an excitatory return there. Both penalized a mechanism that the independent review judged to implement self-weakening. The separate task of proving reciprocal inhibition needs its own evidence.

## Proposition about signs

Let \(x\) include the measured and hidden coordinates of an ODE \(\dot x=f(x,u)\). Let \(S=\operatorname{diag}(s_i)\), where \(s_i=1\) on measured or physically oriented variables and \(s_i\in\{-1,+1\}\) on free hidden coordinates. Set \(w=Sx\), \(w(0)=Sx(0)\) and

\[
 \dot w=S f(Sw,u).
\]

An algebraic readout \(h(x,u)\) becomes \(h(Sw,u)\). Wherever the derivatives exist, \(J_w=S J_x S\). Extend \(s_i=1\) to external drivers. Along a path \(i_0\to\dots\to i_k\), the product of the edge derivatives transforms by

\[
 \prod_{\ell=1}^k s_{i_\ell}s_{i_{\ell-1}}=s_{i_0}s_{i_k}.
\]

All internal signs cancel twice. Consequently a signed complete path between fixed endpoints, and every whole loop product, is invariant. A signed suffix starting from a free latent and ending at an observed variable can flip. This reasoning also holds for the route signs already evaluated on a training grid. A zero, inactive or sign-varying edge keeps its corresponding status. Changing coordinates can require transforming constraints as well. This is *not* permission to negate a named concentration.

## Exact test for a single signed return check

Fix one measured target. Group the tested return paths by the first hidden coordinate on the path. Within a group all signed suffixes flip together. The check asks whether any suffix has the requested sign. The following algorithm finds the range of that presence check.

1. If a fixed group contains the requested sign, or a free group contains both signs, every allowed orientation has a witness.
2. Otherwise any free group with a definite sign can be flipped to supply a witness. Independently orient all free groups to give the other sign to remove every definite witness.
3. If no group can supply the sign, the result is invariant. In the absence of a definite witness, the existing rules keep mixed or inactive evidence unresolved.

The second step is valid because the signs of other internal coordinates cancel in each suffix. Grouping costs \(O(L)\) time and \(O(h)\) working space for total supplied path length \(L\) and \(h\) first hidden coordinates. Sorting the concrete list of flips for deterministic display can cost another \(O(h\log h)\). Generating every path can itself be expensive. The algorithm reuses enumerated paths. This result is exact for one existence check under independent sign changes. The separate alternatives need not be simultaneous across several checks.

## Results and limits

Treating every unnamed hidden coordinate as freely orientable gives a sensitivity analysis. Numerical fits were fixed. Each row describes all candidate realizations in both fitting pools under that reader.

| Reading | Fits with a binding signed return check | Fits with at least one sensitive result | Individual checks | Sensitive checks |
|---|---:|---:|---:|---:|
| Two questions | 255 | 196 | 371 | 289 |
| Direct classification | 423 | 298 | 423 | 298 |

These are **conditional sensitivity counts**. The two rows overlap. They are neither counts of wrong equations nor estimates of how many whole endorsements would flip. Physical meanings, state domains and a fixed parameterization can disallow the coordinate transformation. For a named inhibitor the sign of the last link can be exactly what the user wants. For an unspecified way of weakening the measured response, check the complete causal effect and ask what anchors the meaning of the latent variable. A sign along a path also need not characterize the total nonlinear response.

As an implementation check we enumerated the \(4^5\) labelings of a small graph with two hidden states, both requested signs and all subsets of fixed hidden states. We compared the algorithm against all allowed coordinate changes made directly on the edges, including overlapping routes. A separate matrix exponential check verified identical observed trajectories in a linear example.

## A check of the requested effect

Suppose the measured targets are differential states. Write
\[
 \dot y=f(y,z,u),\qquad \dot z=g(y,z,u),\qquad
 B=\frac{\partial f}{\partial z},\qquad C=\frac{\partial g}{\partial y}.
\]
For a small displacement of \(y_i\) held over a short duration \(\Delta\), freeze the other measured coordinates and inputs along their reference paths. Reset the measured coordinates to the reference at the end of the interval. The hidden change per unit displacement is \(\Delta C e_i+o(\Delta)\), by the variational equation. Thus the leading contribution to the subsequent rate of \(y_i\) through hidden states is \(\Delta (BC)_{ii}+o(\Delta)\) per unit displacement. This is a controlled mathematical perturbation. We do not assume it was experimentally performed.

For an invertible smooth change of hidden coordinates \(w=h(z)\) with Jacobian \(H\), the two blocks become \(BH^{-1}\) and \(HC\), so their product is unchanged. This holds because \(h\) is independent of measured coordinates, and uses the same trajectories and transformed domain. The test generalizes the two-link calculation above to simultaneous paths and arbitrary differentiable hidden coordinate changes that have a differentiable inverse.

[The offline calculation](../scripts/mechanism_scope/return_effect.py) uses the minimum and maximum partial derivatives stored for each edge on the fitted training mesh. It sums enclosing intervals for \(B_{ij}C_{ji}\), taking the four endpoint products for each pair of edges. A wholly negative interval demonstrates local weakening on that mesh, a wholly positive one reinforcement. A zero-crossing interval is inconclusive. A missing two-edge path leaves open longer paths. Given the derivative ranges and a graph indexed by endpoint, the calculation is linear in the number of relevant two-edge paths after indexing. The check is exact for the sign of an enclosing interval of the stored numbers. The intervals can widen under changes of basis even though the underlying product is invariant.

We applied exactly the same calculation to all 24 anonymous models. The two algebraic readouts have no differential target to which this argument applies. The other 22 models supplied 24 target checks. Nineteen intervals were negative, three positive, one inconclusive and one had no such path. There is no reason to prefer negative signs on tasks that do not ask for weakening. These totals indicate coverage, not accuracy.

| Binocular rivalry fit | Left return coefficient | Right return coefficient |
|---|---:|---:|
| Selected `j16+` | −0.106754 | −0.107555 |
| Alternative `j18+` | [4.41e−6, 1.15e−5] | [−0.002378, −5.76e−14] |

The selected model weakens both percepts locally. In the alternative, the left percept reduces its internal state, yet that state has a negative net derivative into the percept rate throughout the recorded points. The product is small and positive. This corroborates the direction of the independent review. Values near zero should not be interpreted as strong effects. These bounds concern the recorded partials, with no guarantee between samples, under measurement noise, or over long stimulation. Strong sustained adaptation needs a separate finite-time check. The experiment did not use this retrospective calculation to choose models.

Run `python -m scripts.mechanism_scope.return_effect output output/mechanism-scope-20261227` after the training replay. It verifies the original anonymous index and writes the sealed `return_effect.json`. The results and physical interpretations are separate from the fixed forecast comparison.
