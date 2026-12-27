# Testing a requested effect in a fitted dynamical system

[Study design](PHASE_C_MECHANISM_EFFECTS_PLAN.md) · [Supplement](PHASE_C_MECHANISM_EFFECTS_EXTENSION.md) · [Results](PHASE_C_MECHANISM_EFFECTS_RESULTS.md) · [Reproduction](PHASE_C_MECHANISM_EFFECTS_REPLAY.md)

## What does an investigator have to specify?

Consider a requirement that a sustained increase of a percept should weaken that same percept through adaptation. The sign of the term containing an unnamed state cannot settle the question. Under \(z\mapsto-z\) that sign can change. A well-defined alternative is to hold the percept slightly above its original trajectory. When the percept is restored instantaneously, does the altered internal state reduce its growth rate?

A precise claim must specify a source, a target, a change to impose, which coordinates to hold fixed, a measured quantity and a time range. Three questions about the same model can have different answers.

| Question | Quantity | What it can establish |
|---|---|---|
| Could the source reach the target through a permitted route? | Active graph paths, forbidden bypasses and shared processes | Wiring or a process witness in this realization |
| How does internal motion change the target rate when measured trajectories are controlled? | Direct partial, initial return, impulse kernel or sustained response | First-order contribution, including cancellation |
| What would the experimenter observe after changing a supplied input? | Freely evolving output and a comparison with hidden motion blocked | Output response under the fitted closed system |

A negative path is an existential claim. A uniformly negative response is a sign restriction on a sum. Neither implies a physical identity for an unobserved coordinate. Requiring one does not authorize requiring the others. This diagnostic attaches **separate answers** to the original record. It does not classify language or change a forecast.

## Algorithm

For a differentiable ODE with fixed fitted parameters, let \(y\) be measured dynamic states, \(z\) internal dynamic states, and \(u\) supplied signals. All measurements and rates below use the model's fixed positive normalization. Initial values, including any dependence on the preparation, are established before intervention. The reference path is the model's own rollout.

| Step | Operation |
|---|---|
| 1. Bind | Reconstruct each deployed equation, check its training loss, preserve the initial state of each event and interpolate its supplied inputs. Do not feed future observations into the ODE. |
| 2. Differentiate | Form the four block derivatives below by automatic differentiation. Enumerate every eligible source and measured target from their roles. |
| 3. Prove what is possible | For constant hidden dynamics use scalar moments and the reduced recurrence. For a supported nonlinear expression infer a forward-invariant sign domain, then bound all signed walks. Store an inconclusive answer whenever sufficient conditions fail. |
| 4. Intervene | Evolve a matrix of first variations along the fitted path. Compare controlled and freely evolving responses. Where meaningful, separate input paths by whether they ever enter an internal coordinate and whether they return through a measured coordinate. |
| 5. Check | Compare successive integration resolutions, verify by direct positive displacements on the fixed review panel, and test changes of coordinates. Flag cancellations that lose precision. |
| 6. Report | For each explicit first-order question, give the proof or bound, sampled evidence, magnitude, evidence against it and any remaining uncertainty. Preserve separate structural requirements and text judgments. |

The [implementation](../scripts/mechanism_effects/) receives roles and equations. It contains no per-system thresholds or tests on the scientific identity of any input or target.

## The hidden return

Write

\[
 \dot y=f(y,z,u),\qquad \dot z=g(y,z,u),\quad w=(y,u),
 \qquad A=f_w,\quad B=f_z,\quad C=g_w,\quad D=g_z .
\]

All four blocks are evaluated along the original trajectory. Clamp \(w\) to its reference plus a small prescribed change \(\varepsilon p(t)\). Its internal variation \(e\) and rate variation \(r\) solve

\[
 \dot e=D(t)e+C(t)p(t),\quad e(0)=0,\qquad r=A(t)p(t)+B(t)e(t).
\]

For a unit change in each source, integrated in parallel from zero, the solution matrix \(E\) satisfies \(\dot E=DE+C\). The direct contribution is \(A\), the contribution remaining when current source values are restored is \(BE\), and their sum is the controlled change of rate. This is a derivative per unit change, not a simulation with an actual change of one unit. An instantaneous perturbation of a measured state is a probe of the equations. An experimenter may be unable to impose it physically.

For an algebraic observation \(y=h(z,u)\), first substitute the observation into the internal ODE. Use \(w=u\), \(A=h_u\), \(B=h_z\), \(C=g_u\), \(D=g_z\) for the substituted law. Here \(A+BE\) changes the **level** of the observation. The measured observation has no independent differential equation to clamp.

**Proposition 1.** For a reference with a unique differentiable flow, the kernel

\[
 K(t,s)=B(t)\Phi_D(t,s)C(s),\quad
 \partial_t\Phi_D(t,s)=D(t)\Phi_D(t,s),\quad\Phi_D(s,s)=I
\]

and the step response \(\int_0^t K(t,s)\,ds=B(t)E(t)\) are invariant under an invertible smooth change of internal coordinates independent of \(y,u\).

*Proof.* The first variation in new coordinates is \(J(t)e(t)\), with \(J\) the Jacobian of the change along the original trajectory. Thus
\(\widetilde D=\dot J J^{-1}+JDJ^{-1}\),
\(\widetilde B=BJ^{-1}\) and \(\widetilde C=JC\). Uniqueness gives
\(\widetilde\Phi(t,s)=J(t)\Phi_D(t,s)J(s)^{-1}\).
Both Jacobians cancel in the product. Variation of constants gives the integral. The same cancellation applies at \(s=t\), where \(K(t,t)=B(t)C(t)\). This last product describes the immediate return per unit duration. It can vanish even if the effect is delayed. ∎

Mixing a measured coordinate into a hidden one changes the intervention that holds the latter fixed. The proposition does not cover such changes. An explicitly named physical amount may also have a prescribed orientation or domain. Those constraints still apply.

## Constant internal dynamics

Fix one source and target with a constant column \(b\) of \(C\), row \(c\) of \(B\) and matrix \(D\) of dimension \(n\). The lag response is \(k(t)=c\exp(Dt)b\). No constancy of the other blocks is needed for this particular kernel.

For the exact calculation each stored numerical coefficient of this linearization is interpreted as a rational number, including binary floating-point coefficients. Conclusions are conditional on those fixed values. They do not include uncertainty from fitting or the numerical evaluation of the Jacobian. An arbitrarily small parameter change can break an exact cancellation.

**Proposition 2.** Compute \(m_j=cD^j b\). Then \(k\equiv0\) if and only if \(m_0,\ldots,m_{n-1}\) vanish. Otherwise the first nonzero moment at order \(j\) determines the initial sign of both the impulse and the sustained response. Their leading terms are \(m_j t^j/j!\) and \(m_j t^{j+1}/(j+1)!\).

*Proof.* The exponential series gives the moments. Cayley–Hamilton expresses every higher power in the span of the first \(n\) powers. Termwise integration gives the step expression. This also shows that \(j+1\) is a lower bound on the number of internal coordinates in any linear realization of that nonzero scalar kernel. ∎

Two examples illustrate what path counting misses.

- With \(D=-I_2\), \(b=(1,1)^\top\), \(c=(1,-1)\), two active paths cancel at **all** lags.
- With \(D=\left(\begin{smallmatrix}-1&0\\1&-1\end{smallmatrix}\right)\), \(b=(1,0)^\top\), \(c=(0,1)\), the immediate return is zero, while \(k(t)=t e^{-t}>0\) for every positive lag.

**Reduction.** Use the first \(2n\) moments to find the least degree monic polynomial \(q\) whose coefficients satisfy \(\sum_\ell q_\ell m_{i+\ell}=0\) for \(0\le i<n\). A filtered residual is generated by the same matrix acting on \(q(D)b\), so \(n\) zero residuals suffice. At the minimal degree \(r\) the leading \(r\)-square Hankel system is nonsingular. A null vector of lower degree would generate \(r\) consecutive zero residuals. The order-\(r\) recurrence would propagate them forever, contradicting minimality. This proves termination and shows \(r\) is the minimal linear realization order for the scalar return. A companion realization of \(q\) with the first \(r\) moments attains it.

**Proposition 3.** For reduced order at most two the sign over all positive lags is decidable exactly.

*Proof.* Orient a nonzero kernel so its first nonzero moment is positive. Order one gives a positive multiple of a real exponential. For \(q(s)=s^2+q_1s+q_0\) set \(\alpha=-q_1/2,\ \Delta=\alpha^2-q_0,\ d=m_1-\alpha m_0\). For \(\Delta<0\) the nonzero sinusoidal factor changes sign. For \(\Delta=0\) the factor multiplying \(e^{\alpha t}\) is \(m_0+dt\). For \(\Delta>0\) it is

\[
 m_0\cosh(\sqrt\Delta t)+d\,\sinh(\sqrt\Delta t)/\sqrt\Delta.
\]

Divide by the positive cosh and use that tanh increases to one. In both real-root cases the factor changes sign exactly when \(d<0\) and \(d^2>m_0^2\Delta\). Undo the orientation. The comparison requires no floating-point root finding. ∎

At higher orders the implementation supplies **sufficient** arguments. It returns unresolved when none apply.

1. With real poles, set \(k_0=k\) and \(k_{i+1}=k_i'-r_i k_i\). Nonnegative initial values of all the factors suffice. Solve backwards from the last zero function using a positive exponential integrating factor. Rational isolating intervals enclose the initial values. A negative leading coefficient at the dominant real pole gives a reversal after positive onset.
2. For distinct rational poles factor out the largest exponential and substitute \(x=e^{-h t}\), with \(h>0\) a common divisor of the rate differences. An odd-multiplicity root in \(0<x<1\) is exactly a sign reversal. Endpoint zeros do not count.
3. For one real pole and a conjugate pair the oriented response after a positive exponential factor is \(a e^{rt}+b\cos(\omega t)+d\sin(\omega t)\). Compare the real term with the oscillation amplitude. A decaying real term leaves an oscillation, a negative growing real term eventually dominates, and a nondecreasing positive term at least as large as the amplitude gives a one-sided sign.
4. Let \(P/Q\) be the reduced transfer. At a rational shift \(d\) for which the shifted denominator is strictly stable, the coefficient of \(x^j\) in \(P(d-x)/Q(d-x)\) is \(\int_0^\infty t^j e^{-dt} k(t)\,dt/j!\). A negative coefficient after positive orientation proves a reversal. Failure to find one proves nothing.

These are exact rational operations on the supplied matrix entries. For a fitted model the inputs to this calculation are the **stored numerical Jacobians**, after floating-point coefficient evaluation. The proof does not include uncertainty in fitting or rounding before the matrix is supplied. The implementation caps the order, polynomial degree and coefficient growth for the more expensive tests. The identity and onset tests require \(O(n^3)\) dense arithmetic using matrix-vector products. Repeated small eliminations for the recurrence take \(O(n^4)\) arithmetic in this implementation. Bit growth and higher-order root isolation have separate costs.

## Time-varying derivatives

For supported factors, infer a Cartesian product of signed half-lines or the full line from the initial states and ranges of the piecewise linear inputs. At a boundary \(x_i=0\) add each possible outward sign of the rate to the current domain. Repeat to closure. Each state can acquire at most two signs. At closure every finite face points inward or is tangent. Local Lipschitz continuity and uniqueness give forward invariance while a solution exists. Evaluate the product rule on that domain, including repeated factors. A possible positive sign means nonnegative with zero still possible.

**Proposition 4.** If every possible nonzero signed walk from a source through the internal subsystem to a specified output has the same sign, the kernel has that weak sign everywhere on the domain.

*Proof.* Absorb each diagonal derivative into a positive time-dependent integrating factor. Iterate the resulting integral equation. Each term is an integral of the product of off-diagonal derivatives, input and output derivatives, and positive factors along a walk. On compact intervals with bounded coefficients this series converges by the exponential-series bound. The sum preserves a common weak sign. With no walk it vanishes. Search the two possible signs at each vertex by reachability in the doubled graph, in \(O(V+E)\) time for an adjacency list, \(O(V^2)\) for this dense implementation. ∎

Mixed walk signs are **inconclusive**. They are not evidence of an actual reversal. This enclosure can lose tightness when the hidden coordinates change. The exact effect remains invariant. An enclosure alone never proves that a pathway is active somewhere.

## Separating routes of an external intervention

For differential observations write \(A=(A_y,A_u)\), \(C=(C_y,C_u)\). Let \(Y,Z\) denote the freely evolving level sensitivities to the independent sustained inputs. Then

\[
 Y'=A_yY+BZ+A_u,\qquad Z'=C_yY+DZ+C_u.
\]

All variations start at zero. Define five additional matrices
\[
 F'=A_yF+A_u,\quad E'=DE+C_u,\quad J'=A_yJ+BE,
 \qquad V'=DV+C_yY,\quad L'=A_yL+BV .
\]

**Proposition 5.** \(Z=E+V\) and \(Y=F+J+L\). The three contributions have the same units. The partition records whether the walk visits a hidden variable and whether it ever crosses from a measured to a hidden variable.

- \(F\) contains paths confined to measured states. It is the response with all hidden variables held to their original time-varying trajectories.
- \(J\) collects paths entering hidden states directly from the input, leaving them for the measured subsystem, and staying in the measured subsystem thereafter.
- \(L\) collects paths with **at least one measured-to-hidden transition**. They can include other measured outputs and any number of returns.

*Proof.* Add the differential equations and use uniqueness. For the path interpretation, expand in directed walks as in Proposition 4 and partition by whether a hidden state is visited and whether a measured-to-hidden transition ever occurs. The last group includes both incoming routes for \(Y\). The partition depends only on the distinction between measured and hidden coordinates, so it survives smooth invertible changes within the hidden coordinates by the same endpoint cancellation as Proposition 1. ∎

In a system with multiple outputs, \(L\) need not involve a feedback cycle. For example, with \(\dot y_1=-y_1+u,\ \dot z=-z+y_1,\ \dot y_2=-y_2-z\), the entire response of \(y_2\) lies in \(L\). The graph is acyclic. Clamping \(y_1\) suppresses this effect, which explains why the controlled return from \(u\) to the second rate vanishes. The field named `return` in the data means \(L\), independent of cycle membership.

The change from allowing hidden motion is \(Y-F=J+L\). The sign of \(F(Y-F)\), entry by entry, tests whether this change opposes what would otherwise happen. A negative product permits a smaller response or a reversal, even one with greater magnitude. When \(F=0\), this comparison is uninformative. An exclusive relay still requires a structural check. A zero first variation cannot exclude a bypass with a vanishing derivative.

**Numerical caveat.** Replacing \(Y\) by \(F+J+L\) in the equation for \(V\) is mathematically exact. If two terms grow large with opposite signs, repeatedly forming that sum in binary64 can destroy the result. The stable implementation evolves the coupled \(Y,Z\) directly and uses \(Y\) to drive the partition. It reports contributions separately. A second implementation evaluates the sensitivity equations and their sum in 72-digit arithmetic using the original reference path and Jacobians. This checks the addition and propagation of the sensitivities. It does not certify the underlying trajectory to 72 digits.

A constant-coefficient step response can itself be checked by Proposition 2 or 3, or by the sufficient tests above. Augment the state with a constant initialized to one and give it zero derivative. The new impulse kernel equals the original step response. The distinction matters even for \(k(t)=(1-t)e^{-t}\). Its impulse changes sign, while its integral \(t e^{-t}\) stays positive.

## Evidence levels and scope

For an explicit signed question, *positive* means nonnegative on the examined interval with activity somewhere. *Negative* is symmetric. All intervals begin at intervention and have positive duration. The initial sign cannot exclude a claim confined to a later window. The analytic records distinguish proof, exclusion, a weak sign bound without activity, and an open question. Numerical records give the direction and magnitude on the grid, reversals within and across events, absence above numerical resolution, or unresolved integration. No probability or statistical significance is inferred from a time-point count.

A structural veto, such as an active direct bypass of required incubation, survives any favorable net response. A shared consumption process, a specified stock orientation and the physical identity of a latent quantity require separate evidence. Opposition at finite times also does not imply asymptotic adaptation to a held stimulus. Attributing a particular mathematical question to an ambiguous sentence remains a language and scientific judgment.
