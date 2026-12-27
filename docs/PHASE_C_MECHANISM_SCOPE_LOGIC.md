# When is a mechanism optional?

The [reading experiment](PHASE_C_MECHANISM_SCOPE_PLAN.md) asks what a sentence entails. The [graph checks](PHASE_C_MECHANISM_SCOPE_METHOD.md) ask whether an equation has a particular property. We can study the second question exactly on a finite class of equations, without using the reader's answers. Section 5 of the offline report lets the reader inspect actual equations on both sides of a proposed implication.

## Two witnesses are enough

Fix a class of models \(\mathcal M\), a consistent set of requirements \(S\), and a precisely defined graph property \(P\). Consider

\[
 \mathcal V_+ = \{M\in\mathcal M:M\models S,\ M\models P\},\qquad
 \mathcal V_- = \{M\in\mathcal M:M\models S,\ M\not\models P\}.
\]

Finding one member of each proves that the property is optional under \(S\). The same two examples prove optionality in any larger class that includes them, provided the predicates keep their meanings. Indeed, the positive example contradicts a prohibition, and the negative example contradicts a requirement. One example does not establish necessity. A numerical search failing to find the other example need not establish its impossibility.

Exhaustion of a finite class gives the stronger conclusion *in that class*. If only the positive side is populated, \(P\) is required. If only the negative side is populated, \(P\) is forbidden. If both are empty, no member meets \(S\). This argument is about logical compatibility. Distinguishing which mechanism the observations support is a separate inference problem. No finite count here is a probability.

### A minimal example

Consider an external input \(u\), an observed output \(y\) and one hidden state \(z\). Suppose the only mechanism requested is a route from \(u\) through a hidden state to \(y\). Compare

\[
 \begin{aligned}
 \dot z &= -4z + u, & \dot y &= -3y + z,\\
 \dot z &= -4z + u, & \dot y &= -3y + z + u.
 \end{aligned}
\]

Both have the required route. Only the first satisfies *exclusive* mediation. A specification demanding that all influence pass through a hidden state adds a genuine restriction. The check then needs a route and a cut test. Delete all hidden states and verify that the input can no longer reach the output. Any remaining route, possibly through other measured states, is a bypass.

Likewise, requiring a contribution of one sign need not prohibit a separate contribution of the other sign. In

\[
 \dot y=-3y+u-z_1+z_2,\qquad
 \dot z_1=-4z_1+y,\qquad
 \dot z_2=-5z_2+y,
\]

one internal state inhibits the output and another excites it. Omitting \(z_2\) preserves the inhibitory return. The sign of one path need not equal the sign of the total response. These are mathematical examples. They make no claim about the presence of any particular process in the data.

## Executable control

[The enumeration](../scripts/mechanism_scope/witnesses.py) uses up to two internal states. For \(i=1,2\), take

\[
 \dot y=-3y+a u+\sum_i c_i z_i,\qquad
 \dot z_i=-(3+i)z_i+b_i u+d_i y,\qquad
 a,b_i,c_i,d_i\in\{-1,0,1\}.
\]

Omit a state if its triple vanishes. Otherwise require both a nonzero output coefficient and at least one incoming connection. Require an input route to the output. The state matrix has strictly negative diagonal entries. Each diagonal magnitude exceeds the sum of the off-diagonal magnitudes in its row. Every eigenvalue has strictly negative real part by the Gershgorin disk theorem. Thus the systems are stable. An input route cannot cancel identically in the transfer function numerator \(a+\sum_i c_i b_i/(s+3+i)\) because the poles are distinct. This does not imply statistical identifiability under a particular input schedule.

We checked 2,187 coefficient patterns and retained 842. These count labeled assignments, including parameterizations that can be observationally equivalent. We evaluated 13 properties in two ways. One uses graph traversal. The other evaluates \(a,\ b_i c_i,\ d_i c_i\) and \(c_i\) directly, including whether each return has an incoming output dependency. The two implementations agreed throughout. For each of the 156 ordered pairs of distinct properties, we required the first and checked the second. Both outcomes had explicit examples in 139 pairs. Eleven implications held and six conjunctions were impossible within this class. The 11 implications are also valid by the definitions of these path predicates. Every converse has a concrete counterexample.

A separate [graph control](../scripts/mechanism_scope/graph_controls.py) checks 78,125 assignments on seven potential connections, including inactive and mixed-sign edges, another measured state and bypasses. Missing evidence in this partial-information setting is kept distinct from a proven absence.

With \(h\) labeled internal coordinates the linear control examines \(3^{1+3h}\) assignments before filtering. For \(p\) properties and \(N\) retained examples, a single truth table supports \(O(Np^2)\) pairwise checks after evaluation of the predicates. This diagnostic is deliberately small and independent of forecasting. It cannot certify that the natural-language reader chose the right logical premise, that a path has its assigned physical meaning, or that a good fit requires that path.
