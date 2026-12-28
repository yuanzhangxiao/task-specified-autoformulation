"""Run one of LLM-SR's selected programs in a separate, confined process.

LLM-SR's own search executes every program it scores. Outside that search,
this is the one place a program it selected is executed, as Phase C's plan
declares (``llm_sr_programs`` states the exception to the rule against it).
The parent has already checked the program's syntax tree against an
allowlist; this process is the second guard:

- it can import only numpy, math and the listed scipy modules, all imported
  before the program is read;
- the program's namespace holds what LLM-SR's specification module defines
  (``np``, ``MAX_NPARAMS``, ``params``) and a short list of builtins;
- it cannot write a file, and on Linux its memory is limited;
- the parent limits its time and kills it past the limit.

The request comes on standard input and the reply goes to standard output,
both as JSON, so neither side reads anything that can run code. This script
imports nothing from its package.
"""

from __future__ import annotations

import builtins
import json
import math
import os
import resource
import sys
import time
import types
from itertools import pairwise

import numpy as np
import scipy
import scipy.integrate
import scipy.interpolate
import scipy.ndimage
import scipy.signal
import scipy.special
from scipy.optimize import minimize

#: Their specification template fixes the parameter vector length.
MAX_NPARAMS = 10

#: What an import inside a program may bind, by module name.
MODULES = {
    "numpy": np,
    "math": math,
    "scipy": scipy,
    "scipy.integrate": scipy.integrate,
    "scipy.interpolate": scipy.interpolate,
    "scipy.ndimage": scipy.ndimage,
    "scipy.signal": scipy.signal,
    "scipy.special": scipy.special,
}

#: Builtins a program may name: arithmetic, containers, iteration and the
#: exceptions their guards raise and catch. Nothing that reads attributes by
#: name, compiles text, or reaches files, the process or the interpreter.
BUILTIN_NAMES = (
    "abs", "all", "any", "bool", "complex", "dict", "divmod", "enumerate",
    "filter", "float", "frozenset", "globals", "hasattr", "int", "isinstance",
    "iter", "len", "list", "locals", "map", "max", "min", "next", "pow", "print",
    "range", "repr", "reversed", "round", "set", "slice", "sorted", "str", "sum",
    "tuple", "zip",
    "ArithmeticError", "AssertionError", "AttributeError", "Exception",
    "FloatingPointError", "ImportError", "IndexError", "KeyError",
    "LookupError", "NameError", "NotImplementedError", "OverflowError",
    "RecursionError", "RuntimeError", "RuntimeWarning", "StopIteration",
    "TypeError", "UnboundLocalError", "UserWarning", "ValueError", "Warning",
    "ZeroDivisionError",
)

#: The memory a program may use, in bytes, where the system enforces it.
MEMORY_LIMIT = 4 * 1024**3


#: Packages whose own parts may be imported while a program runs.
PACKAGES = frozenset({"numpy", "scipy"})

_REAL_IMPORT = builtins.__import__


def _import(name, globals=None, locals=None, fromlist=(), level=0):
    """The import statement inside a program: listed modules only.

    numpy's compiled code imports its own private parts lazily, through the
    builtins of whichever frame called it, so ``x.mean()`` in a program
    imports ``numpy._core._methods`` through this function. Parts of numpy
    and scipy are therefore passed to the real import; a program cannot
    name one, because the allowlist refuses such an import.
    """
    root = name.split(".")[0]
    if level == 0 and name in MODULES:
        # `import scipy.signal` binds the top-level package, as Python's does.
        return MODULES[name] if fromlist else MODULES[root]
    if level == 0 and root in PACKAGES:
        return _REAL_IMPORT(name, globals, locals, fromlist, level)
    raise ImportError(f"import of {name!r} is not allowed")


#: What a program may ask an array or a number for with ``getattr``. Attributes that
#: open files, such as ``dump``, are not among them.
GETTABLE = frozenset({
    "T", "columns", "dt", "dtype", "imag", "index", "name", "ndim", "real", "shape",
    "size", "time", "values",
})


class NotOffered(AttributeError):
    """``getattr`` for something that this process does not offer."""


def _getattr(item, name, *default):
    """``getattr`` for a few names of arrays and numbers, and for nothing else."""
    if type(name) is not str or name not in GETTABLE:
        raise NotOffered("this name is not offered")
    if type(item) is not np.ndarray and not isinstance(item, (np.generic, int, float)):
        raise NotOffered("only arrays and numbers can be asked")
    return getattr(item, name, *default)


def _builtins() -> dict:
    allowed = {name: getattr(builtins, name) for name in BUILTIN_NAMES}
    allowed["__import__"] = _import
    allowed["getattr"] = _getattr
    return allowed


def _confine() -> bool:
    """Forbid writing files and limit memory; whether memory was limited."""
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    try:
        resource.setrlimit(resource.RLIMIT_AS, (MEMORY_LIMIT, MEMORY_LIMIT))
    except (ValueError, OSError):  # macOS does not enforce an address-space limit
        return False
    return True


def _namespace() -> dict:
    """What a program finds around it, as in their specification module."""
    return {
        "__builtins__": _builtins(),
        "__name__": "llm_sr_program",
        "np": np,
        "MAX_NPARAMS": MAX_NPARAMS,
        "params": [1.0] * MAX_NPARAMS,
    }


def _load(source: str, name: str):
    """Define the program as their specification module would, and return it."""
    namespace = _namespace()
    exec(compile(source, "<llm-sr program>", "exec"), namespace)
    return namespace[name]


def _fresh(source: str, name: str):
    """The program, defined anew for every call.

    A program can keep something from one call to the next, for example in a global
    name. A forecast must not depend on what was computed before it.
    """
    code = compile(source, "<llm-sr program>", "exec")

    def call(*arguments):
        namespace = _namespace()
        exec(code, namespace)
        return namespace[name](*arguments)

    return call


def _refit(function, request: dict) -> dict:
    """Their evaluate's fit, call for call: BFGS from all ones over the table.

    As in their specification, the program receives the columns of one input
    array, so a program that changes its inputs in place changes them for
    the next trial vector too, as it did in their search.
    """
    inputs = np.asarray(request["inputs"], dtype=float)
    outputs = np.asarray(request["outputs"], dtype=float)
    columns = [inputs[:, index] for index in range(inputs.shape[1])]

    def loss(params):
        y_pred = function(*columns, params)
        return np.mean((y_pred - outputs) ** 2)

    loss_partial = lambda params: loss(params)  # noqa: E731
    result = minimize(loss_partial, [1.0] * MAX_NPARAMS, method="BFGS")
    return {"x": [float(value) for value in result.x], "fun": float(result.fun)}


def _rows(function, inputs: np.ndarray, params: np.ndarray) -> np.ndarray:
    """The program's output over fresh copies of some rows, one per row."""
    fresh = inputs.copy()
    value = np.asarray(
        function(*[fresh[:, index] for index in range(fresh.shape[1])],
                 params.copy()),
        dtype=float,
    )
    if value.shape == (1, len(fresh)):  # their loss reads a row vector as a column
        value = value[0]
    if value.shape not in {(), (1,), (len(fresh),)}:
        raise ValueError(
            f"the program returned shape {value.shape} for {len(fresh)} rows"
        )
    return np.broadcast_to(value, (len(fresh),))


def _evaluate(function, request: dict) -> dict:
    """Outputs on the whole table, and how much removing later rows changes them.

    Each cut keeps the rows before it. A program that reads only earlier rows
    gives the same output on them whether or not later rows are present. A
    cut the program cannot run on is recorded with its error.
    """
    inputs = np.asarray(request["inputs"], dtype=float)
    params = np.asarray(request["parameters"], dtype=float)
    whole = np.array(_rows(function, inputs, params))
    changes: list[float | None] = []
    errors: list[str | None] = []
    for cut in request["cuts"]:
        try:
            prefix = _rows(function, inputs[:cut], params)
        except Exception as exc:
            changes.append(None)
            errors.append(f"{type(exc).__name__}: {exc}")
            continue
        changes.append(float(np.max(np.abs(prefix - whole[:cut]))))
        errors.append(None)
    return {"outputs": whole.tolist(), "changes": changes, "errors": errors}


def _so_far(run: np.ndarray, rows: int, length: int) -> np.ndarray:
    """The rows of a run so far, followed by copies of the last one up to ``length``.

    LLM-SR's evaluator hands a program one table of always the same length, and some
    programs need that: a delay of five rows stops on four, and the weights of a filter
    can depend on the number of rows. The copies hold nothing that is not known yet.
    """
    copies = np.repeat(run[rows - 1 : rows], max(length - rows, 0), axis=0)
    return np.concatenate([run[:rows], copies])


def _rollout(functions, request: dict) -> dict:
    """Step each trajectory along its grid with the trapezoid (Heun) rule.

    The programs see only the trajectory's rows so far: the simulated targets
    and the supplied channels. The output for the last row is the derivative
    there. A predictor step adds the next row, the derivative is taken again
    on it, and the two derivatives are averaged. With ``table_rows`` the rows
    so far are followed by copies of the last one up to that length
    (``_so_far``).
    """
    targets = list(request["target_columns"])
    params = [np.asarray(item, dtype=float) for item in request["parameters"]]
    step = float(request["step"])
    seconds = float(request["seconds_per_trajectory"])
    length = int(request.get("table_rows", 0))
    results = []
    for values in request["trajectories"]:
        history = np.array(values, dtype=float)
        deadline = time.monotonic() + seconds

        def slope(rows: int, history=history, deadline=deadline) -> np.ndarray:
            if time.monotonic() > deadline:
                raise TimeoutError(f"the rollout ran past {seconds:g} s")
            derivative = np.array([
                _rows(function, _so_far(history, rows, length), vector)[rows - 1]
                for function, vector in zip(functions, params, strict=True)
            ])
            if not np.isfinite(derivative).all():
                raise FloatingPointError("the derivative is not finite")
            return derivative

        row = 0
        try:
            state = history[0, targets].copy()
            current = slope(1)
            for row in range(1, len(history)):
                history[row, targets] = state + step * current
                predicted = slope(row + 1)
                state = state + 0.5 * step * (current + predicted)
                if not np.isfinite(state).all():
                    raise FloatingPointError("the state is not finite")
                history[row, targets] = state
                current = slope(row + 1)
        except Exception as exc:
            results.append(
                {"ok": False, "row": row, "reason": f"{type(exc).__name__}: {exc}"}
            )
            continue
        results.append({"ok": True, "predictions": history[:, targets].tolist()})
    return {"trajectories": results}


def _alone(function, inputs: np.ndarray, params: np.ndarray) -> float:
    """How far the output on each row alone strays from the whole table's.

    A program of the current values gives each row the same output whether
    or not the other rows are present. The largest difference is returned as
    a fraction of the largest output; a NaN on one side only is infinite.
    """
    whole = np.array(_rows(function, inputs, params))
    alone = np.array([
        _rows(function, inputs[row : row + 1], params)[0]
        for row in range(len(inputs))
    ])
    with np.errstate(invalid="ignore"):
        same = (alone == whole) | (np.isnan(alone) & np.isnan(whole))
        difference = np.where(same, 0.0, np.abs(alone - whole))
    difference = np.where(np.isnan(difference), np.inf, difference)
    largest = float(np.nanmax(np.abs(whole))) if whole.size else 0.0
    scale = largest if math.isfinite(largest) and largest > 0.0 else 1.0
    return float(np.max(difference, initial=0.0)) / scale


def _is_ours(error: BaseException) -> bool:
    """Whether an error is this process's fault and says nothing about the program.

    That is a builtin or a part of a module that LLM-SR's evaluator offers and this
    process does not, or the memory limit. A name that exists nowhere, a variable that
    was never set and an attribute of ``None`` are the program's own mistakes.
    """
    if isinstance(error, (ImportError, MemoryError, NotOffered)):
        return True
    if isinstance(error, AttributeError):
        return isinstance(getattr(error, "obj", None), types.ModuleType)
    if isinstance(error, NameError) and not isinstance(error, UnboundLocalError):
        return hasattr(builtins, error.name or "")
    return False


def _obstacle(function, request: dict, params: np.ndarray) -> dict | None:
    """Why a program cannot be computed in a forecast, or None if it can.

    As in a forecast, it gets one run, and of that run the rows up to some row with
    copies of that row behind them. It has to run and to give finite values
    (``stops``), and the true later rows must not change a value (``ahead``). The first
    row of a run is left out of that comparison: a difference between rows has nothing
    before it there, and many programs take the one after it.
    """
    table = np.asarray(request["inputs"], dtype=float)
    runs = np.split(table, np.cumsum(request["rows"])[:-1])
    try:
        largest = float(np.max(np.abs(_rows(function, table, params)), initial=0.0))
        if not math.isfinite(largest):
            raise FloatingPointError("a value is not finite")
        for number, (run, wanted) in enumerate(
            zip(runs, request["look_at"], strict=True)
        ):
            true = np.array(_rows(function, _so_far(run, len(run), len(table)), params))
            if not np.isfinite(true[: len(run)]).all():
                raise FloatingPointError("a value is not finite")
            for row in wanted:
                now = _rows(function, _so_far(run, row + 1, len(table)), params)
                if not np.isfinite(now[row]):
                    raise FloatingPointError("a value is not finite")
                change = np.abs(now[1 : row + 1] - true[1 : row + 1])
                if not (change <= float(request["tolerance"]) * largest).all():
                    return {"ahead": {"run": number, "row": row}}
    except Exception as exc:
        if _is_ours(exc):
            raise
        return {"stops": f"{type(exc).__name__}: {exc}"[:200]}
    return None


def _look(function, fresh, request: dict) -> dict:
    """What is wrong with a program, with its coefficients or with LLM-SR's own fit."""
    began = time.process_time()
    if request["parameters"] is None:
        fitted = _refit(function, request)
    else:
        fitted = {"x": request["parameters"], "fun": None}
    middle = time.process_time()
    found = _obstacle(fresh, request, np.asarray(fitted["x"], dtype=float))
    return {
        **fitted,
        "found": found,
        "fit_seconds": middle - began,
        "look_seconds": time.process_time() - middle,
    }


def _solve(functions, request: dict) -> dict:
    """Integrate programs of the current values as the shared evaluator would.

    A diagnostic, not the sealed rollout. First each program must give every
    row of the check table the same output alone as with the whole table; if
    one does not, nothing is integrated. Each trajectory is then integrated
    with ``solve_ivp`` from its first row, restarted wherever a supplied
    channel's slope changes, the supplied channels interpolated linearly
    between rows, as the shared evaluator integrates an equation. A
    derivative that is not finite fails the trajectory, as it does there.
    """
    targets = list(request["target_columns"])
    params = [np.asarray(item, dtype=float) for item in request["parameters"]]
    check = np.asarray(request["check_inputs"], dtype=float)
    alone: list[dict] = []
    for function, vector in zip(functions, params, strict=True):
        try:
            alone.append({"change": _alone(function, check, vector), "error": None})
        except Exception as exc:
            alone.append({"change": None, "error": f"{type(exc).__name__}: {exc}"})
    if any(
        item["change"] is None or item["change"] > float(request["tolerance"])
        for item in alone
    ):
        return {"alone": alone, "trajectories": None}
    seconds = float(request["seconds_per_trajectory"])
    maximum = request["max_step"]
    results = []
    for values, times in zip(request["trajectories"], request["times"], strict=True):
        table = np.array(values, dtype=float)
        grid = np.asarray(times, dtype=float)
        supplied = [column for column in range(table.shape[1])
                    if column not in targets]
        deadline = time.monotonic() + seconds
        row = table[0].copy()
        calls = [0]

        def derivative(when, state, table=table, grid=grid, supplied=supplied,
                       row=row, deadline=deadline, calls=calls):
            if time.monotonic() > deadline:
                raise TimeoutError(f"the integration ran past {seconds:g} s")
            calls[0] += 1
            for column in supplied:
                row[column] = np.interp(when, grid, table[:, column])
            row[targets] = state
            value = np.array([
                _rows(function, row[None, :], vector)[0]
                for function, vector in zip(functions, params, strict=True)
            ])
            if not np.isfinite(value).all():
                raise FloatingPointError("the derivative is not finite")
            return value

        boundaries = np.zeros(len(grid), dtype=bool)
        boundaries[[0, -1]] = True
        for column in supplied:
            slopes = np.diff(table[:, column]) / np.diff(grid)
            boundaries[1:-1] |= slopes[1:] != slopes[:-1]
        indices = np.flatnonzero(boundaries)
        states = np.empty((len(grid), len(targets)), dtype=float)
        states[0] = table[0, targets]
        start = 0
        try:
            for start, end in pairwise(indices):
                solution = scipy.integrate.solve_ivp(
                    derivative,
                    (float(grid[start]), float(grid[end])),
                    states[start],
                    t_eval=grid[start : end + 1],
                    method=request["method"],
                    rtol=float(request["rtol"]),
                    atol=float(request["atol"]),
                    max_step=np.inf if maximum is None else float(maximum),
                )
                if not solution.success:
                    raise RuntimeError(f"integration failed: {solution.message}")
                states[start : end + 1] = solution.y.T
            if not np.isfinite(states).all():
                raise FloatingPointError("the state is not finite")
        except Exception as exc:
            results.append({"ok": False, "row": int(start), "rhs_calls": calls[0],
                            "reason": f"{type(exc).__name__}: {exc}"})
            continue
        results.append(
            {"ok": True, "predictions": states.tolist(), "rhs_calls": calls[0]}
        )
    return {"alone": alone, "trajectories": results}


def main() -> None:
    """Read one request, run it, write one reply; nothing else is printed."""
    reply_stream = sys.stdout
    request = json.loads(sys.stdin.read())
    memory_limited = _confine()
    sys.stdout = open(os.devnull, "w")  # noqa: SIM115 - what a program prints
    started = time.monotonic()
    try:
        functions = [
            _load(source, name)
            for source, name in zip(
                request["sources"], request["names"], strict=True
            )
        ]
        fresh = [
            _fresh(source, name)
            for source, name in zip(
                request["sources"], request["names"], strict=True
            )
        ]
        mode = request["mode"]
        if mode == "refit":
            (function,) = functions
            reply = _refit(function, request)
        elif mode == "evaluate":
            (function,) = functions
            reply = _evaluate(function, request)
        elif mode == "rollout":
            reply = _rollout(fresh, request)
        elif mode == "solve":
            reply = _solve(fresh, request)
        elif mode == "look":
            (function,), (anew,) = functions, fresh
            reply = _look(function, anew, request)
        else:
            raise ValueError(f"unknown mode {mode!r}")
    except BaseException as exc:
        reply = {"error": f"{type(exc).__name__}: {exc}"}
    reply["memory_limited"] = memory_limited
    reply["seconds"] = round(time.monotonic() - started, 3)
    reply_stream.write(json.dumps(reply))
    reply_stream.flush()


if __name__ == "__main__":
    main()
