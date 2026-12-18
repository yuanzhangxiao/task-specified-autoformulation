"""Bounded training refits under event, target and input-response safeguards."""

from __future__ import annotations

import numpy as np

from autoformalism.research import fit_contrasts
from autoformalism.research.feature_refit import FeatureSearch, _square
from autoformalism.research.revision_search import PAIR_WEIGHT, PEAK_SHARE
from autoformalism.research.staged_fit_search import Search, weights
from autoformalism.research.training_route_refit import PER_TARGET, TOTAL, windows

ROUND_OFF = 2e-8


def limits(reference: dict) -> dict:
    """Protect every target's worst event, including ties, from any regression."""
    events = reference["events"]
    worst = {n: max(e[n] for e in events.values()) for n in reference["per_target"]}
    return {
        "nmse": TOTAL * reference["nmse"],
        "per_target": {n: PER_TARGET * v for n, v in reference["per_target"].items()},
        "events": {
            k: {n: v if v == worst[n] else PER_TARGET * v for n, v in e.items()}
            for k, e in events.items()
        },
        "total_by_event": {
            k: PER_TARGET * float(np.mean(list(e.values()))) for k, e in events.items()
        },
    }


def search_caps(engine: Search, reference: dict) -> np.ndarray:
    """Order event, target and pooled caps as in the constraint Jacobian."""
    caps = limits(reference)
    return (
        np.array(
            [
                *[
                    caps["events"][r.trajectory_id][n]
                    for n in engine.names
                    for r in engine.rows
                ],
                *[caps["per_target"][n] for n in engine.names],
                caps["nmse"],
            ]
        )
        + ROUND_OFF / 2
    )


def violations(reference: dict, trial: dict) -> list[str]:
    """Check the finer replay, even for terminations reported as successful."""
    cap = limits(reference)
    lost = []
    if trial["nmse"] > cap["nmse"] + ROUND_OFF:
        lost.append("overall")
    for name, v in cap["per_target"].items():
        if trial["per_target"][name] > v + ROUND_OFF:
            lost.append(name)
    for event, row in cap["events"].items():
        after = trial["events"][event]
        if np.mean(list(after.values())) > cap["total_by_event"][event] + ROUND_OFF:
            lost.append(event)
        lost.extend(f"{event}/{n}" for n, v in row.items() if after[n] > v + ROUND_OFF)
    return sorted(set(lost).union(lost_responses(reference, trial)))


def lost_responses(reference: dict, trial: dict) -> list[str]:
    """Preserve public compliance, measured reversals and previously good pairs."""
    lost = sorted(set(trial["reasons"]) - set(reference["reasons"]))
    for before, after in zip(reference["landmarks"], trial["landmarks"], strict=True):
        if before.get("reversal_retained") and not after.get("reversal_retained"):
            lost.append(f"reversal/{before['trajectory_id']}/{before['target']}")
    for pair in fit_contrasts.regressions(reference["contrasts"], trial["contrasts"]):
        lost.append(f"{pair['driver']}/{pair['target']}/{pair['on']}/{pair['off']}")
    return sorted(set(lost))


class ProtectedSearch(FeatureSearch):
    """Keep both starts on the same frozen loss and reference constraints."""

    # An exact boundary solution can cross a gate when independently replayed.
    # Only the internal constraints move. The external checks stay unchanged.
    contrast_reserve = 1e-5

    def __init__(
        self,
        engine: Search,
        reference: dict,
        rare: list[str],
        budget: int,
        *,
        extra=(),
        shape=None,
    ):
        self.limit = budget
        self.shape = shape
        self.best = None
        self.pairs = []
        self.weight = weights(engine.rows, engine.names, rare, reference["points"])
        guards = []
        self.signs = []
        for pair in reference["contrasts"]["pairs"]:
            if not pair["informative"] or not (pair["sign_ok"] or pair["mandatory"]):
                continue
            (at,) = windows(engine, {"target": pair["target"], "pairs": [pair]})
            if pair["adequate"]:
                guards.append(at[:4])
            else:
                if pair["sign_ok"]:
                    j, on, off, peak, _, _ = at
                    self.signs.append(
                        (
                            j,
                            on.start + peak,
                            off.start + peak,
                            pair["observed"] / engine.scale[j],
                        )
                    )
                if pair["mandatory"]:
                    self.pairs.append(at)
        self.caps = search_caps(engine, reference)
        super().__init__(
            engine,
            reference["fit"]["parameters"],
            {
                k: float(np.mean(list(row.values())))
                for k, row in reference["events"].items()
            },
            self.residual,
            np.full_like(engine.start, -np.inf),
            np.full_like(engine.start, np.inf),
            contrasts=guards,
            extra=extra,
        )
        for floor in self.floors:
            for j, name in enumerate(engine.names):
                if engine.contract["target_domains"][name] == "nonnegative":
                    floor[j, floor[j] == 0] = -1e-11
        # Domain-only donor grids never enter the trajectory objective. Leave
        # room at added knots for the minimum to move on independent replay.
        originals = {r.trajectory_id: r.time for r in engine.rows}
        for row, floor in zip(extra, self.floors[len(engine.rows) :], strict=True):
            new = ~np.isin(row.time, originals[row.trajectory_id])
            for j, name in enumerate(engine.names):
                offset = engine.spec.get("evidence", {}).get("offsets", {}).get(name)
                if offset:
                    floor[j] += np.maximum(0.0, row.auxiliaries[offset])
                floor[j, new] += 1e-5 * engine.scale[j]

    def residual(self, errors: np.ndarray) -> np.ndarray:
        """Reweight repeated misses and include observed rare contrast waveforms."""
        ordinary = (errors * self.weight[..., None]).reshape(-1, errors.shape[-1])
        parts = [ordinary / np.sqrt(len(ordinary))]
        if self.shape is not None:
            focus = self.shape(errors)
            parts.append(focus * np.sqrt(PAIR_WEIGHT / len(focus)))
        for ch, on, off, peak, rms, amp in self.pairs:
            diff = errors[ch, on] - errors[ch, off]
            share = PAIR_WEIGHT / len(self.pairs)
            parts.extend(
                [
                    diff * (np.sqrt(share * (1 - PEAK_SHARE) / len(diff)) / rms),
                    diff[peak : peak + 1] * (np.sqrt(share * PEAK_SHARE) / amp),
                ]
            )
        values = np.concatenate(parts)
        return values * np.sqrt(len(values))

    def additional_guards(self, errors: np.ndarray) -> tuple[np.ndarray, ...]:
        """Include specialized constraints before retaining a feasible iterate."""
        return ()

    def evaluate(self, z, derivatives=False):
        if self.calls >= self.limit:
            raise TimeoutError
        errors, features, matrix = super().evaluate(z, derivatives)
        per_event = np.stack(
            [
                [_square(row[s][1:]) for s in self.slices[: len(self.e.rows)]]
                for row in errors
            ]
        )
        scores = np.vstack(
            (
                per_event.reshape(-1, errors.shape[-1]),
                per_event.mean(axis=1),
                per_event.mean(axis=(0, 1)),
            )
        )
        guards = -scores / self.caps[:, None]
        guards[:, 0] += 1
        signs = []
        for j, on, off, observed in self.signs:
            # The normalized predicted change divided by the signed observed
            # change must be positive at the observed peak.
            slack = (errors[j, on] - errors[j, off]) / observed
            slack[0] += 1 - 1e-7
            signs.append(slack)
        values = np.vstack((matrix, guards, *signs, *self.additional_guards(errors)))
        if values[1:, 0].min() >= -1e-8 and (
            self.best is None or values[0, 0] < self.best[0]
        ):
            self.best = (
                float(values[0, 0]),
                dict(zip(self.e.keys, self.decode(z).tolist(), strict=True)),
            )
        return errors, features, values

    def run(self, start: dict) -> dict:
        """Keep a feasible intermediate without calling it settled."""
        self.best = None
        self.calls = self.jacobians = 0
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                shot = self.solve(start, limit=self.limit)
        except (
            TimeoutError,
            ArithmeticError,
            RuntimeError,
            np.linalg.LinAlgError,
        ) as error:
            loss, params = self.best or (None, None)
            shot = {
                "parameters": params,
                "feature_mse": loss,
                "terminal": None,
                "success": False,
                "stop": "budget"
                if isinstance(error, TimeoutError)
                else "numerical_failure",
                "calls": self.calls,
                "jacobians": self.jacobians,
            }
        return shot | {
            "terminal_matches": bool(
                shot["success"]
                and shot["parameters"] is not None
                and shot["terminal"] == shot["parameters"]
            )
        }
