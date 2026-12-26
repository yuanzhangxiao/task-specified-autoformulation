"""Clean expansion runs shared by several test modules. Development schedules only."""

from functools import cache

from autoformalism.benchmarks.expansion.events import training
from autoformalism.benchmarks.expansion.holdout import development
from autoformalism.benchmarks.expansion.simulate import integrate
from autoformalism.benchmarks.expansion.systems import SYSTEMS


@cache
def trained(key, law="canonical"):
    system = SYSTEMS[key]
    return integrate(system, law, training(system))


@cache
def held(key, law="canonical"):
    system = SYSTEMS[key]
    return integrate(system, law, development(system))
