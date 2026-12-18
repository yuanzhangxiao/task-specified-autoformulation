# Does the decline depend on a fourth driver?

**Several driver windows predict a downturn.** In this post-hoc sensitivity check, allowing one to three drivers to contribute gave 2.89% mean absolute percentage error (MAPE) at ages 25–84. A gradual loss of contribution with each driver predicted almost the same oldest-group rate. The European curve supplies little evidence for an abrupt or universal threshold at driver four.

## What changed

The [D2 simulator](../scripts/deg_finite.py) can accumulate more than four drivers. Its usual census reports everyone with four or more together. We repeated the same simulated histories while retaining counts up to 48 drivers. For all 19 fitness schedules and 512 histories per schedule, the total and all four previously recorded cumulative counts matched exactly at all 101 annual censuses. Eighteen was the maximum driver count observed at these censuses. The simulation had no artificial cap at four.

Let $Q_j(a,T)$ denote the mean within-population fraction carrying at least $j$ drivers at age $a$ under a selection schedule centered at age $T$. A hypothesis for incidence is

$$
I(a)=C\sum_T w_T [Q_1(a,T)-Q_K(a,T)].
$$

The upper boundary $K$ is **exclusive**. For $K=4$, all cells with one, two or three drivers contribute equally. All cells with four or more contribute zero. This expresses eligibility for a putative event. It does not simulate a malignant event, remove a cell from the competition or follow a specific clone to diagnosis.

In the softer model, a cell with exactly $j\ge1$ drivers contributes $r^{j-1}$, with $0\le r\le1$. This is exactly equivalent at the level of the mean rate to mixing upper boundaries independently of $T$. For $0\le r<1$, set $P(K=k)=(1-r)r^{k-2}$ for $k\ge2$. The chance that a cell with $j$ drivers contributes under a randomly drawn boundary is $P(K>j)=r^{j-1}$. The $r=1$ limit counts all mutants. A continuous decrease in the contribution per cell and varying eligibility windows across tissues can therefore yield identical rates.

## European comparison

We used the same [European registry counts](DEGREGORI_DOWNTURN.md) and [timing grid](../scripts/deg_shapes.py). The timing weights are proportional to $\exp[-(T-m)^2/(2s^2)]$ at $T=0,5,\ldots,90$. The fitted $m$ and $s$ parameterize the discrete weights. They need not equal the actual mean and standard deviation after truncation.

Fitting used only the twelve five-year groups from 25–29 through 80–84. We minimized Poisson count deviance, profiling the multiplicative scale $C$ and searching $m$ from 0 to 90 and $s$ from 2 to 45 with five deterministic starts. The softer model adds one free parameter, with two initial values for each start. We froze every fitted model before scoring the open group, modeled as uniform person-time over 85–94. All European rates had already been examined in earlier work. This is a retrospective extrapolation check. No other registries entered the analysis.

| Upper boundary | $m$ | $s$ | Deviance, 25–84 | MAPE, 25–84 | Rate, 80–84 → 85+ | MAPE, 25+ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 57.53 | 12.06 | 20141.0 | 11.99% | 1912 → 1292 | 13.51% |
| 3 | 55.78 | 13.91 | 2284.7 | 3.48% | 2058 → 1658 | 4.17% |
| 4 | 53.35 | 14.13 | 2369.5 | 2.89% | 2122 → 1834 | 2.91% |
| 5 | 51.09 | 13.91 | 4275.1 | 4.03% | 2160 → 1962 | 4.00% |
| 6 | 49.35 | 13.58 | 6643.6 | 5.25% | 2199 → 2089 | 5.63% |
| 7 | 48.26 | 13.33 | 8805.1 | 6.02% | 2233 → 2222 | 6.88% |
| 8 | 47.73 | 13.18 | 10201.4 | 6.42% | 2255 → 2326 | 7.68% |
| 9 | 47.50 | 13.11 | 10887.4 | 6.61% | 2266 → 2387 | 8.10% |
| 10 | 47.41 | 13.07 | 11161.0 | 6.69% | 2270 → 2414 | 8.29% |
| All mutants | 47.36 | 13.05 | 11298.7 | 6.74% | 2272 → 2430 | 8.39% |
| Geometric, $r=0.604$ | 53.54 | 13.19 | 2354.6 | 3.51% | 2101 → 1836 | 3.48% |
| Observed | | | | | 2088 → 1895 | |

Rates are per 100,000 person-years. The lowest training deviance occurred at $K=3$, which peaked a group early at 75–79. The lowest training MAPE occurred at $K=4$. The fitted schedule center moves earlier as eligibility extends to higher driver counts. Holding $m=50$ changed the deviance winner to $K=5$ (deviance 5176, MAPE 4.83% at 25–84 and 4.66% at 25+, rates 2097 → 1846). With that restriction, $K=4$ had 8.88% MAPE at 25+ and predicted 1889 → 1436. The softer fit gave $r=0.819$ and 4.87% MAPE at 25+.

### Predictions sensitive to the oldest ages

Varying the upper age of the final group while preserving the fitted parameters moved the predicted rate substantially. The last column shows the implied population-weighted fraction with at least four drivers at exact ages under the fitted mixture. These are predictions in hypothetical tissue pools. The registry does not measure the fractions.

| Link | 85–89 | 85–94 | 85–99 | Fraction with ≥4 drivers, 80 → 90 |
| --- | ---: | ---: | ---: | ---: |
| $K=3$ | 1836 | 1658 | 1468 | 18.82% → 40.50% |
| $K=4$ | 1982 | 1834 | 1659 | 23.67% → 46.73% |
| $K=5$ | 2077 | 1962 | 1811 | 28.10% → 52.49% |
| Geometric | 1963 | 1836 | 1692 | 21.98% → 45.96% |

An independent measure of the timing distribution or of progression rates among high-driver cells could challenge this interpretation. In particular, both the geometric and finite-window models assume a diminished contribution from advanced cells. Their success cannot by itself explain why those cells would leave the pool at risk, whether diagnoses are delayed, or how often new tumors are recorded.

## Reproduction

The [analysis](../scripts/deg_cutoffs.py) uses the existing D2 lock, [library](../scripts/deg_library.py) and European snapshot. Replay checks the source hashes, panel and checkpoints. Fitted results are under `output/deg-study/cutoffs/`.

```sh
python -m scripts.deg_cutoffs
python -m pytest -q tests/test_deg_cutoffs.py
```

This calculation reproduces the table of alternative upper ages from the saved annual driver fractions.

```python
import json
import numpy as np
from scripts import deg_cutoffs as c

q = []
for t in c.events.CENTERS:
    with np.load(c.ROOT / f"t{t}.npz") as data:
        q.append(data["tails"])
q = np.stack(q)
for row in json.loads((c.ROOT / "locked.json").read_text())["fits"]:
    if row["fixed"] or row["link"] not in (3, 4, 5, "soft"):
        continue
    w = c.shapes.mix(row["center"], row["width"])
    p = np.einsum("t,tak->ak", w, c.shapes.midpoint(q))
    risk = c.weights(row["link"], p.shape[1] - 1, row["decay"])
    rate = -np.diff(p, axis=-1) @ risk * row["scale"]
    print(row["link"], [rate[85:end].mean() for end in (90, 95, 100)])
    print(w @ q[:, [80, 90], 3] * 100)
```
