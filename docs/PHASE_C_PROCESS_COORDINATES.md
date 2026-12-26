# What variation in starting values can establish

26 December 2026. This diagnostic uses the fitted process graph and **training** starts. It was derived after selection. It cannot change a forecast or turn a numerical fit into an identification of a hidden quantity.

## A coordinate change can hide a shared process

Write the normalized measured differential states as \(y\in\mathbb R^d\), the hidden states as \(z\in\mathbb R^h\), and one named process with scalar rate \(v(y,z,u)\) as

\[
\binom{\dot y}{\dot z}=\binom{p}{q}v(y,z,u)+\binom{f}{g},\qquad p\ne0,\quad q\ne0.
\]

For example, \(p=q=-1\) describes one unit of loss in each of two equations. Subtracting the first balance from the second cancels that flux. Can an equivalent representation do so while also respecting the common hidden preparation?

Suppose each experiment starts from the same unknown \(z_*\), the starts \(y_j\) are known exactly, and the measured coordinates are fixed. Consider the class of invertible affine changes \(w=A z+B y+c\) with \(A\) nonsingular. Keep the process decomposition fixed and carry along the transformed domain and all initial conditions. Let \(S=\mathrm{span}\{y_j-y_1\}\).

**Proposition.** Such a change can eliminate the coefficient of this particular process from every hidden balance and preserve a common hidden start on all supplied experiments if and only if \(p\notin S\).

**Proof.** Equality of the transformed starts requires \(B S=0\). The new hidden coefficient is \(Aq+Bp\). If \(p\in S\), this is \(Aq\ne0\). Otherwise there is a linear functional \(\ell\) vanishing on \(S\) with \(\ell(p)=1\). Choose \(w=z-q\ell(y-y_1)\). This invertible change preserves \(w(0)=z_*\) in every supplied experiment and cancels \(q\) exactly. Substituting the inverse throughout preserves the measured trajectories. ∎

The implementation gives either the combination expressing \(p\) in measured start differences or the coefficients of \(\ell\). It uses exact fractions of the stored numbers. With \(n\) starts, elimination costs \(O(nd^2)\) arithmetic operations per column and \(O(nd+d^2)\) space, excluding bit growth. The diagnostic declines noisy starts or a different preparation policy. Different scalings of the measured axes require transforming both \(p\) and the starts. Decimal rounding or tiny artificial perturbations can change rank. An extension to uncertain starts needs a separate error model.

## Two different outcomes with the same test

* In respiration the selected shared nutrient loss has \(p=q=-1\). The 16 training trajectories have three distinct starting nutrient concentrations, including 15.9545 and 21.5855. The measured differences span the one-dimensional space. Thus \(w=z-y\) would cancel the shared flux but assign different hidden initial values to runs required to share one. No invertible affine change of this class can remove that flux and preserve those starts.
* In the incubation example, the flow leaving the intermediate and entering the measured fraction has \(p=1,\ q=(0,-1)^\top\). The measured starts coincide. Replacing the second stock by the sum of that stock and the measured fraction removes that transfer from its balance and preserves common preparation. The measured equation still contains the transfer through the recovered stock. This does not produce an instantaneous bypass.

These conclusions apply to a **specified rate column**. A transformed state may need a different physical domain, and the transformed equation may fall outside the constructor. The converse construction preserves common preparation on the supplied starts only. A task demanding it on additional initial values can impose stronger constraints. Other realizations, nonlinear changes, cancellation between rate functions, inventing another process, or refitting a different model are outside the proposition. The respiration example does not prove that the hidden variable measures oxygen.
