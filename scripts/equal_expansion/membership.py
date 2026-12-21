"""Auditor-only tests of rate-family membership, independent of any fit.

An identity gives an inclusion witness. For exclusion, allow *all* columns
in a block simultaneously, including the affine parent. Nonzero interval
pivots of the augmented matrix certify that even this relaxation cannot
represent the truth. A failed rank check is inconclusive.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property, lru_cache

import numpy as np

from scripts.curve_families import grammar

from . import panel

PRECISION = 130
SEED = 6122207
Polynomial = dict[tuple[str, ...], Fraction]


def _merge(parts: Sequence[tuple[tuple[str, ...], Fraction]]) -> Polynomial:
    out = defaultdict(Fraction)
    for symbols, gain in parts:
        out[tuple(sorted(symbols))] += gain
    return {k: x for k, x in out.items() if x}


def _multiply(left: Polynomial, right: Polynomial) -> Polynomial:
    if len(left) * len(right) > 4096:
        raise ValueError("Excessive polynomial expansion")
    return _merge([(a + b, v * w) for a, v in left.items() for b, w in right.items()])


def _formal(
    node: ast.AST, env: dict[str, Polynomial], normalize: bool = False
) -> Polynomial:
    """Normalize rational operations, treating analytic functions as formal atoms."""
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.Constant):
        return {(): Fraction(node.value)}
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return {k: -v for k, v in _formal(node.operand, env, normalize).items()}
    if isinstance(node, ast.Call):
        arg = sorted(_formal(node.args[0], env, normalize).items())
        name = node.func.id
        offset = {}
        gain = Fraction(1)
        if normalize and name == "sigmoid":
            name = "tanh"
            gain = Fraction(1, 2)
            offset = {(): gain}
            arg = [(k, v / 2) for k, v in arg]
        if name in {"sin", "tanh"}:
            if not arg:
                return offset
            if arg[0][1] < 0:
                arg = [(k, -v) for k, v in arg]
                gain = -gain
        if name == "exp" and not arg:
            return {(): Fraction(1)}
        return offset | {(f"{name}({arg!r})",): gain}
    if isinstance(node, ast.BinOp):
        left = _formal(node.left, env, normalize)
        right = _formal(node.right, env, normalize)
        if isinstance(node.op, (ast.Add, ast.Sub)):
            sign = 1 if isinstance(node.op, ast.Add) else -1
            return _merge([*left.items(), *((k, sign * v) for k, v in right.items())])
        if isinstance(node.op, ast.Mult):
            return _multiply(left, right)
        if isinstance(node.op, ast.Pow):
            value = left
            for _ in range(node.right.value - 1):
                value = _multiply(value, left)
            return value
        if isinstance(node.op, ast.Div):
            if set(right) == {()}:
                return {k: v / right[()] for k, v in left.items()}
            # grammar.bind already checked the entire denominator's domain.
            atom = f"reciprocal({sorted(right.items())!r})"
            return _multiply(left, {(atom,): Fraction(1)})
    raise ValueError("Outside the formal identity check")


@lru_cache(maxsize=1024)
def _tree(text: str) -> ast.AST:
    return grammar.compile_shape(text)


@dataclass(frozen=True)
class Term:
    """A checked family, with argument positions following declared input order."""

    family: str
    scale: int
    arguments: tuple[int, ...]

    def __post_init__(self):
        if len(self.arguments) not in (1, 2) or not set(self.arguments) <= {0, 1}:
            raise ValueError("Expected one or two declared argument positions")
        grammar.bind(_tree(self.family), self.scale, *("a" for _ in self.arguments))

    @classmethod
    def read(cls, row: dict, slots: dict) -> Term:
        args = row["arguments"]
        term = cls(
            row["family"], row["scale"], tuple(list(slots).index(a) for a in args)
        )
        bound = grammar.bind(
            _tree(term.family), term.scale, *(slots[k]["text"] for k in args)
        )
        if row["expression"] != bound:
            raise ValueError("Binding disagrees with the recorded column")
        return term

    def _terms(self, normalize: bool) -> Polynomial:
        env = {
            var: {(str(arg),): Fraction(self.scale)}
            for var, arg in zip("XY", self.arguments, strict=False)
        }
        # Centering constants are absorbed by the freely fitted intercept.
        terms = _formal(_tree(self.family), env, normalize)
        return {k: v for k, v in terms.items() if k}

    @cached_property
    def formal(self) -> Polynomial:
        return self._terms(False)

    @cached_property
    def canonical(self) -> Polynomial:
        """Also replace sigmoids by affine transforms of tanh inside products."""
        return self._terms(True)


def witness(law: panel.Law, terms: Sequence[Term]) -> list[tuple[int, Fraction]]:
    """Exhibit an exact identity. No conclusion follows from an empty list."""
    if law.outer in panel.OUTSIDE:
        return []
    target = Term(law.label(), law.scale, (0, 1)).formal
    if not target:
        raise ValueError("Degenerate planted rate")
    singles = {}
    for i, term in enumerate(terms):
        shape = term.formal
        if len(shape) == 1:
            singles.setdefault(next(iter(shape)), (i, next(iter(shape.values()))))
        if target.keys() == shape.keys():
            factors = {v / shape[k] for k, v in target.items()}
            if len(factors) == 1:
                return [(i, factors.pop())]
    if len(target) <= 3 and target.keys() <= singles.keys():
        return [(singles[k][0], v / singles[k][1]) for k, v in target.items()]
    return []


def _compute(node: ast.AST, env: dict, functions: dict[str, Callable]):
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_compute(node.operand, env, functions)
    if isinstance(node, ast.Call):
        return functions[node.func.id](_compute(node.args[0], env, functions))
    if isinstance(node, ast.BinOp):
        a = _compute(node.left, env, functions)
        b = _compute(node.right, env, functions)
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.Pow):
            return a**b
        if isinstance(node.op, ast.Div):
            return a * functions["one"]() / b
    raise ValueError("Unexpected operation")


class Probes:
    """Interval values at dyadic points strictly inside the compressed domain."""

    def __init__(self, size: int, seed: int = SEED, digits: int = PRECISION):
        from mpmath.ctx_iv import MPIntervalContext

        self.iv = iv = MPIntervalContext()
        iv.dps = digits
        q = np.random.default_rng(seed).integers(-768, 769, (size, 2))
        self.xy = [tuple(iv.mpf(int(v)) / 1024 for v in p) for p in q]
        self.functions = {
            "identity": lambda z: z,
            "one": lambda: iv.mpf(1),
            "tanh": lambda z: 1 - 2 / (1 + iv.exp(2 * z)),
            "sigmoid": lambda z: 1 / (1 + iv.exp(-z)),
            "sin": iv.sin,
            "exp": iv.exp,
            "gaussian": lambda z: iv.exp(-(z**2)),
            "square": lambda z: z**2,
            "atan": lambda z: iv.atan2(z, iv.mpf(1)),
            "asinh": lambda z: iv.log(z + iv.sqrt(1 + z**2)),
        }

    def affine(self) -> list[list]:
        iv = self.iv
        return [
            [iv.mpf(1)] * len(self.xy),
            *[[iv.log((1 + p[i]) / (1 - p[i])) / 2 for p in self.xy] for i in range(2)],
        ]

    def column(self, term: Term) -> list:
        node = _tree(term.family)
        return [
            _compute(
                node,
                {
                    var: term.scale * pair[j]
                    for var, j in zip("XY", term.arguments, strict=False)
                },
                self.functions,
            )
            for pair in self.xy
        ]

    def truth(self, law: panel.Law) -> list:
        """The nonzero gain and constant centering cannot affect the rank."""
        f, iv = self.functions, self.iv
        values = []
        if law.gain == 0:
            raise ValueError("Zero planted gain")
        for x, y in self.xy:
            a = law.a * f[law.left](law.scale * x)
            b = law.b * f[law.right](law.scale * y)
            z = {"+": a + b, "-": a - b, "*": a * b}[law.op] / law.divisor
            if law.outer == "envelope":
                num, den = law.power.as_integer_ratio()
                val = iv.exp(-iv.mpf(num) / den * iv.log(1 + z**2))
            else:
                val = f[law.outer](z)
            values.append(val)
        return values


def project(basis: Sequence[list], others: Sequence[list]) -> list[list]:
    """Eliminate common columns once by interval row operations with pivoting."""
    rows = [list(row) for row in zip(*basis, *others, strict=True)]
    if len(rows) <= len(basis) or not others:
        raise ValueError("Need an extra row and at least one column to test")
    for j in range(len(basis)):
        k = max(range(j, len(rows)), key=lambda i: abs(float(rows[i][j].mid)))
        rows[j], rows[k] = rows[k], rows[j]
        pivot = rows[j][j]
        if 0 in pivot:
            raise ArithmeticError("Rank not certified. Do not classify as outside.")
        tail = rows[j][j + 1 :]
        for i in range(j + 1, len(rows)):
            factor = rows[i][j] / pivot
            rows[i][j + 1 :] = [
                v - factor * w for v, w in zip(rows[i][j + 1 :], tail, strict=True)
            ]
    return [
        list(v)
        for v in zip(*(row[len(basis) :] for row in rows[len(basis) :]), strict=True)
    ]


def independent(common: Sequence[Term], extras: Sequence[Term]) -> tuple[Term, ...]:
    """Drop only extra columns that provably add nothing to the full span."""
    pivots: dict[tuple[str, ...], Polynomial] = {}
    retained = []
    for i, term in enumerate([*common, *extras]):
        row = term.canonical.copy()
        while row:
            key = max(row)
            factor = row[key]
            if key not in pivots:
                pivots[key] = {k: v / factor for k, v in row.items()}
                if i >= len(common):
                    retained.append(term)
                break
            for k, v in pivots[key].items():
                if value := row.get(k, 0) - factor * v:
                    row[k] = value
                else:
                    row.pop(k, None)
    return tuple(retained)


def certify(
    probes: Probes,
    common: Sequence[Term],
    blocks: Sequence[tuple[Term, ...]],
    laws: Sequence[panel.Law],
    pairs: Sequence[Sequence[int]] | None = None,
) -> list[list[list[tuple[int, Fraction]]]]:
    """Prove a legal representation or exclude even the unrestricted block span."""
    distinct = list(dict.fromkeys(t for block in blocks for t in block))
    if (
        not blocks
        or not laws
        or len(probes.xy) <= len(common) + 3 + max(map(len, blocks))
    ):
        raise ValueError("Incomplete membership check")
    shared = [*probes.affine(), *(probes.column(t) for t in common)]
    reduced = project(
        shared,
        [*(probes.column(t) for t in distinct), *(probes.truth(law) for law in laws)],
    )
    idx = dict(zip(distinct, reduced[: len(distinct)], strict=True))
    targets = reduced[len(distinct) :]
    results = []
    if pairs is None:
        pairs = [range(len(laws))] * len(blocks)
    for block, ids in zip(blocks, pairs, strict=True):
        # Only the negative certificate uses the enlarged span. An exact
        # witness must refer to the actual columns under the three-term cap.
        basis = independent(common, block)
        remaining = project([idx[t] for t in basis], [targets[j] for j in ids])
        group = []
        for j, row in zip(ids, remaining, strict=True):
            law = laws[j]
            representation = witness(law, [*common, *block])
            excluded = any(0 not in x for x in row)
            if bool(representation) == excluded:
                raise ArithmeticError(f"Unresolved membership for {law.label()}")
            group.append(representation)
        results.append(group)
    return results
