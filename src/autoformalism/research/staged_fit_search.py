"""Bounded, training-only search for the public staged graph and formula."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.optimize import least_squares

from autoformalism.fitting.confidence_checks import sensitivity
from autoformalism.research import discovery_checks as checks
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.fit_progress import Monitor
from autoformalism.staged_topology import content_hash

POINT_SHARE = 0.20
EVENT_FACTOR = 4.0


def weights(rows: list, names: list[str], rare: list[str], points: list[dict]):
    """Give each event equal total mass before a bounded rare-event boost."""
    indices = defaultdict(list)
    for p in points:
        indices[p["trajectory_id"], p["target"]].append(p["index"])
    mass = np.array([EVENT_FACTOR if r.trajectory_id in rare else 1.0 for r in rows])
    mass *= sum(len(r.time) for r in rows) / mass.sum()
    blocks = []
    for event, row in zip(mass, rows, strict=True):
        w = np.full((len(names), len(row.time)), event / len(row.time))
        for k, name in enumerate(names):
            picks = indices.get((row.trajectory_id, name))
            if picks:
                w[k] *= 1 - POINT_SHARE
                w[k, picks] += event * POINT_SHARE / len(picks)
        blocks.append(w)
    return np.sqrt(np.concatenate(blocks, axis=1))


class Search:
    """Reuse the compiled flow, starts, scales and fixed coordinates across arms."""

    def __init__(self, contract, spec, train, support, seed):
        self.contract, self.spec, self.train = contract, spec, train
        self.unreachable = set(support["unused_inputs"])
        fixed = support["fixed"]
        self.rows = solver._rows(train, "train")
        self.names = sorted(self.rows[0].targets)
        self.graph = spec["graph"]
        self.formula = solver.validate_formula(self.graph, spec["formula"])
        self.set_resolution(2)
        self.obs = solver._targets(self.rows, self.names)
        mag = np.maximum(np.max(abs(self.obs), axis=1), 1e-8)
        self.scale = np.maximum((self.obs / mag[:, None]).std(axis=1) * mag, 1e-8)
        self.scales = dict(zip(self.names, self.scale.tolist(), strict=True))
        self.keys = self.model.parameters
        self.start = self.vector(self.formula["parameters"])
        self.free = np.array([k not in fixed for k in self.keys], dtype=bool)
        if any(self.formula["parameters"][k] != v for k, v in fixed.items()):
            raise ValueError("Fixed coordinates must retain declared values")
        self.units = np.maximum(abs(self.start), 0.01)
        perturb = np.random.default_rng(seed).normal(size=len(self.keys))
        self.starts = (self.start, self.start + perturb * 0.25 * self.units * self.free)

    def set_resolution(self, substeps: int) -> None:
        """Rebuild every compiled flow before assembling a new optimization stage."""
        solver.replay_grid(substeps)
        model = solver._Rollout(self.graph, self.formula, self.names, substeps)
        records = [model.record(r) for r in self.rows]
        self.substeps, self.model, self.records = substeps, model, records

    def vector(self, params: dict) -> np.ndarray:
        return np.array([params[k] for k in self.keys], dtype=float)

    def _admissible(self, values: list) -> bool:
        """Do not overwrite a sampled-feasible checkpoint with a domain failure."""
        offsets = self.spec["evidence"].get("offsets", {})
        transfer = self.spec["evidence"].get("transfer")
        for (y, x), row in zip(values, self.rows, strict=True):
            for k, name in enumerate(self.names):
                if self.contract["target_domains"][name] == "positive":
                    if y[k].min() <= 0:
                        return False
                elif y[k].min() < -1e-10:
                    return False
                if (
                    name in offsets
                    and (y[k] - row.auxiliaries[offsets[name]]).min() < -1e-10
                ):
                    return False
            if transfer and x[self.model.states.index(transfer[0])].min() < -1e-10:
                return False
        return True

    def search(
        self, initial, weight, limit: int, *, soft_limit: int | None = None
    ) -> dict:
        """Count every trial, including derivative calls, and save the best point."""
        calls = failures = 0
        best, loss = None, np.inf
        terminal = None
        checkpoint = None
        monitor = (
            Monitor(self.units[self.free], soft_limit, limit)
            if soft_limit is not None and self.free.any()
            else None
        )

        def residual(free):
            nonlocal calls, failures, loss, best, checkpoint
            if calls >= limit or (monitor is not None and not monitor.allow()):
                raise TimeoutError
            if monitor is not None and calls == monitor.soft and best is not None:
                # A smaller objective on this grid may fail independent replay.
                checkpoint = {
                    "parameters": dict(zip(self.keys, best.tolist(), strict=True)),
                    "objective": loss,
                }
            calls += 1
            x = self.start.copy()
            x[self.free] = free
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    values = self.model.run(self.records, x)
                    e = solver._residual(values, self.obs, self.scale) * weight
                    score = float(np.mean(e**2))
            except ArithmeticError:
                failures += 1
                if monitor is not None:
                    monitor.evaluated(free, None)
                return np.full(self.obs.size, 1e10)
            admissible = (monitor is not None or score < loss) and self._admissible(
                values
            )
            if monitor is not None:
                monitor.evaluated(free, score if admissible else None)
            if score < loss and admissible:
                best, loss = x, score
            return e.ravel()

        try:
            if self.free.any():
                result = least_squares(
                    residual,
                    initial[self.free],
                    x_scale=self.units[self.free],
                    **({"callback": monitor.accepted} if monitor is not None else {}),
                )
                stop = result.message if result.success else "solver_limit"
                if result.success:
                    terminal = self.start.copy()
                    terminal[self.free] = result.x
            else:
                residual(initial[self.free])
                stop = "fixed"
                terminal = self.start
        except TimeoutError:
            stop = "budget"
        except (ArithmeticError, np.linalg.LinAlgError):
            stop = "numerical_failure"
        record = {
            "calls": calls,
            "failures": failures,
            "stop": stop,
            "terminal_matches": False,
        }
        if monitor is not None:
            record["progress"] = monitor.receipt()
            if checkpoint is not None:
                record["progress"]["soft_checkpoint"] = checkpoint
        # An unconstrained solver can stop at an invalid point while the saved
        # feasible incumbent is much earlier. Its stop cannot qualify that point.
        if terminal is not None:
            endpoint = {
                "parameters": dict(zip(self.keys, terminal.tolist(), strict=True))
            }
            verified = self.replay(endpoint)
            record["terminal"] = endpoint
            if best is not None and verified is not None:
                delta = abs(terminal - best) / np.maximum(abs(best), self.units)
                record["terminal_matches"] = bool(np.all(delta <= 1e-6))
        if best is None:
            return record | {"parameters": None}
        return record | {
            "parameters": dict(zip(self.keys, best.tolist(), strict=True)),
            "objective": loss,
        }

    def replay(self, point: dict) -> tuple[dict, dict] | None:
        """Require both rollout grids, sampled domains, and the original graph."""
        params = point["parameters"]
        if params is None:
            return None
        fit = {
            "status": "fitted",
            "graph_sha256": content_hash(self.graph),
            "formula_sha256": content_hash(self.formula),
            "parameters": params,
            "scales": self.scales,
            "effective_sources": solver._effective_sources(
                self.graph, self.formula, params
            ),
        }
        if self.substeps != 2:
            fit["rk4_substeps"] = self.substeps
        replay = checks.replay(self.spec, fit, self.train, "train", self.contract)
        point["replay_reasons"] = replay["reasons"]
        if replay["reasons"]:
            return None
        point["training_nmse"] = replay["nmse"]
        return fit, replay

    def information(self, params: dict) -> dict:
        """Screen local sensitivity and event concentration. Never certify rank."""
        x = self.vector(params)
        units = np.maximum(abs(x), self.units)
        calls = 0

        def predict(z):
            nonlocal calls
            calls += 1
            values = self.model.run(self.records, z)
            return solver._residual(values, self.obs, self.scale)

        if not self.keys:
            return {"calls": 0, "status": "fixed"}
        columns, asymmetric, dominant = [], [], {}
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                ref = predict(x)
                cuts = np.cumsum([len(r.time) for r in self.rows])[:-1]
                for i, key in enumerate(self.keys):
                    step = np.zeros_like(x)
                    step[i] = units[i] * 1e-5
                    right = (predict(x + step) - ref) / step[i]
                    left = (ref - predict(x - step)) / step[i]
                    diff = (right + left) / 2
                    columns.append(diff.ravel())
                    norm = np.linalg.norm(diff)
                    if np.linalg.norm(right - left) > 0.01 * max(norm, 1e-10):
                        asymmetric.append(key)
                    energy = np.add.reduceat((diff**2).sum(axis=0), np.r_[0, cuts])
                    if norm * units[i] > 1e-8 and energy.max() >= 0.9 * energy.sum():
                        j = int(np.argmax(energy))
                        dominant[key] = {
                            "event": self.rows[j].trajectory_id,
                            "fraction": float(energy[j] / energy.sum()),
                        }
                matrix = np.column_stack(columns)
                record = sensitivity(matrix, units, tuple(self.keys))
        except (ArithmeticError, np.linalg.LinAlgError):
            return {"calls": calls, "status": "unresolved"}
        return {
            "calls": calls,
            "status": "asymmetric" if asymmetric else "local_screen",
            "asymmetric": asymmetric,
            "concentrated": dominant,
            "sensitivity": record,
        }
