"""Scaling benchmarks for the operations of polder.

The script measures the main cases at several sizes and writes the times to a JSON file.
It does not run with the test suite. With `--check-ratios`, it exits with an error when
the time grows by more than a factor of 20 for a growth of the size by a factor of 10.
A linear cost or an `n log n` cost gives a ratio near 10, and a quadratic cost gives a
ratio near 100. The limit is high because the times on a shared machine vary.

Usage:

    uv run python benchmarks/run.py --sizes 10000 100000 1000000 --output results.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable

import jax
import jax.numpy as jnp
import narwhals as nw
import numpy as np
import polars as pl

import polder as pld

RATIO_LIMIT = 20.0
GROWTH = 10


def measure(function: Callable[[], object], repeats: int = 5) -> float:
    """Return the shortest time of `repeats` calls in seconds."""
    function()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        times.append(time.perf_counter() - start)
    return min(times)


def make_labels(size: int, *, strings: bool, order: np.ndarray | None = None):
    """Make a label frame with unique rows, in the given order."""
    ids = np.arange(size) if order is None else order
    columns = {"id": ids}
    if strings:
        columns["name"] = np.array([f"n{i}" for i in ids])
    return pl.DataFrame(columns)


def alignment_cases(size: int) -> dict[str, Callable[[], object]]:
    """A binary operation at the three levels of alignment."""
    rng = np.random.default_rng(0)
    cases: dict[str, Callable[[], object]] = {}
    for strings in (False, True):
        kind = "string" if strings else "integer"
        values = rng.random(size)
        labels = make_labels(size, strings=strings)
        array = pld.from_values_and_labels(values, [labels])
        equal = pld.from_values_and_labels(values, [make_labels(size, strings=strings)])
        order = rng.permutation(size)
        shuffled = pld.from_values_and_labels(
            values[order], [make_labels(size, strings=strings, order=order)]
        )
        cases[f"binary same object, {kind} labels"] = lambda a=array: a + a
        cases[f"binary equal rows, {kind} labels"] = lambda a=array, b=equal: a + b
        cases[f"binary other order, {kind} labels"] = lambda a=array, b=shuffled: a + b
    return cases


def pivot_cases(size: int) -> dict[str, Callable[[], object]]:
    """`pivot` and `unpivot` of a long frame in random order with two axes."""
    side = max(int(np.sqrt(size)), 2)
    rng = np.random.default_rng(0)
    values = rng.random((side, side))
    labels = [
        pl.DataFrame({"x": np.arange(side)}),
        pl.DataFrame({"t": np.arange(side)}),
    ]
    array = pld.from_values_and_labels(values, labels)
    merged = array.unpivot(axes_to_merge=[(0, 1)])
    return {
        "unpivot two axes": lambda: array.unpivot(axes_to_merge=[(0, 1)]),
        "pivot one axis": lambda: merged.pivot(axis_labels_to_pivot={0: ["t"]}),
    }


def reduction_cases(size: int) -> dict[str, Callable[[], object]]:
    """A reduction over one axis, and a reduction over the label columns of an axis in
    groups of 100 entries."""
    rng = np.random.default_rng(0)
    values = rng.random(size)
    members = np.arange(size)
    labels = pl.DataFrame({"group": members // 100, "member": members % 100})
    array = pld.from_values_and_labels(values, [labels])
    jax_array = pld.from_values_and_labels(jnp.asarray(values), [labels])

    def jax_sum() -> object:
        result = pld.sum(jax_array, over={0: ["member"]})
        jax.block_until_ready(result.values())
        return result

    return {
        "sum over the axis": lambda: pld.sum(array),
        "sum over a label column": lambda: pld.sum(array, over={0: ["member"]}),
        "sum over a label column, JAX": jax_sum,
    }


def jit_chain_case(size: int) -> dict[str, Callable[[], object]]:
    """A chain of calls of a jitted function, which measures the cost per call."""
    labels = make_labels(size, strings=True)
    state = {
        "array": pld.from_values_and_labels(jnp.ones(size), [labels]),
        "function": jax.jit(lambda a: a * 2.0),
    }
    state["array"] = state["function"](state["array"])

    def step() -> object:
        state["array"] = state["function"](state["array"])
        jax.block_until_ready(state["array"].values())
        return state["array"]

    return {"jit chain call": step}


def chain_cases(size: int) -> dict[str, Callable[[], object]]:
    """A chain of additions and filters on four arrays, for the eager and the deferred
    implementation. The labels have an integer column and a string column with 100 groups,
    in another random order for each array. The deferred array computes at the end."""
    rng = np.random.default_rng(0)
    selected = [f"g{i}" for i in range(10)]
    group_of = rng.integers(0, 100, size)

    def make(implementation, seed: int):
        order = np.random.default_rng(seed).permutation(size)
        labels = pl.DataFrame({
            "id": order,
            "group": np.array([f"g{group_of[i]}" for i in order]),
        })
        values = np.random.default_rng(seed).random(size)
        return pld.from_values_and_labels(
            values, [labels], implementation=implementation
        )

    def chain(a, b, c, d):
        in_group = nw.col("group").is_in(selected)
        even = nw.col("id") % 2 == 0
        result = a + b
        result = result[in_group]
        result = result + c[in_group]
        result = result[even]
        result = result * d[in_group & even]
        return result.values()

    cases = {}
    for name, implementation in (("eager", pld.EAGER), ("deferred", pld.DEFERRED)):
        arrays = [make(implementation, seed) for seed in range(1, 5)]
        cases[f"chain of filters, {name}"] = lambda arrays=arrays: chain(*arrays)
    return cases


def fixed_cost_cases() -> dict[str, Callable[[], object]]:
    """The cost of an operation on a small array, which is dominated by the label work."""
    array = pld.from_values_and_labels(
        np.ones(1000), [pl.DataFrame({"id": np.arange(1000)})]
    )
    return {
        "small array: x + x": lambda: array + array,
        "small array: x + 1": lambda: array + 1,
        "small array: sin(x)": lambda: pld.sin(array),
        "small array: x[:500]": lambda: array[:500],
    }


def run(sizes: list[int]) -> dict[str, dict[str, float]]:
    results: dict[str, dict[str, float]] = {}
    for size in sizes:
        cases = {
            **alignment_cases(size),
            **pivot_cases(size),
            **reduction_cases(size),
            **jit_chain_case(size),
            **chain_cases(size),
        }
        for name, function in cases.items():
            results.setdefault(name, {})[str(size)] = measure(function)
    results_fixed = {
        name: {"1000": measure(function, repeats=200)}
        for name, function in fixed_cost_cases().items()
    }
    return {**results, **results_fixed}


def check_ratios(results: dict[str, dict[str, float]]) -> list[str]:
    """Return a message for each case that grows faster than the limit."""
    failures = []
    for name, times in results.items():
        sizes = sorted(int(size) for size in times)
        for small, large in zip(sizes, sizes[1:]):
            if large != small * GROWTH:
                continue
            ratio = times[str(large)] / max(times[str(small)], 1e-9)
            if ratio > RATIO_LIMIT:
                failures.append(
                    f"{name}: the time grew by {ratio:.1f} from {small} to {large}."
                )
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sizes", type=int, nargs="+", default=[10_000, 100_000])
    parser.add_argument("--output", default=None)
    parser.add_argument("--check-ratios", action="store_true")
    arguments = parser.parse_args()

    results = run(arguments.sizes)
    for name, times in results.items():
        print(
            name, {size: f"{seconds * 1e3:.3f} ms" for size, seconds in times.items()}
        )
    if arguments.output:
        with open(arguments.output, "w") as output:
            json.dump(results, output, indent=2)
    if arguments.check_ratios:
        failures = check_ratios(results)
        for failure in failures:
            print(failure, file=sys.stderr)
        return 1 if failures else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
