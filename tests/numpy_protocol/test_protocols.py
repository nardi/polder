"""Tests for the NumPy protocols of the frame-labeled arrays."""

from __future__ import annotations

import inspect
import re
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl
import pytest

import polder as pld
from polder.numpy_protocol import functions as function_module
from polder.numpy_protocol.functions import FUNCTION_ADAPTERS
from polder.numpy_protocol.ufuncs import (
    ELEMENTWISE_FUNCTION_NAMES,
    REDUCTION_FUNCTION_NAMES,
)

IMPLEMENTATIONS = [pld.EAGER, pld.LAZY, pld.DEFERRED]
IMPLEMENTATION_IDS = ["eager", "lazy", "deferred"]

ROWS = pl.DataFrame({"row": np.arange(3)})
COLUMNS = pl.DataFrame({"column": ["a", "b"]})


@pytest.fixture(params=IMPLEMENTATIONS, ids=IMPLEMENTATION_IDS)
def implementation(request):
    return request.param


def make_array(values: Any, implementation: Any) -> Any:
    values = np.asarray(values)
    return pld.from_values_and_labels(
        values, [ROWS, COLUMNS][: values.ndim], implementation=implementation
    )


def values_of(result: Any) -> Any:
    """The values of a labeled array, or the unchanged result of another type."""
    if isinstance(result, (tuple, list)):
        return [values_of(item) for item in result]
    if hasattr(result, "values"):
        return np.asarray(result.values())
    return result


def assert_same(actual: Any, expected: Any) -> None:
    actual = values_of(actual)
    expected = values_of(expected)
    if isinstance(expected, (tuple, list)):
        assert len(actual) == len(expected)
        for actual_item, expected_item in zip(actual, expected):
            np.testing.assert_allclose(actual_item, expected_item)
    else:
        np.testing.assert_allclose(actual, expected)


FLOATS = np.array([[0.2, 0.5], [0.7, 0.9], [0.4, 0.1]])
OTHER_FLOATS = np.array([[0.3, 0.6], [0.2, 0.8], [0.5, 0.4]])
INTEGERS = np.array([[1, 2], [3, 4], [5, 6]])
OTHER_INTEGERS = np.array([[2, 1], [1, 2], [2, 1]])
BOOLEANS = np.array([[True, False], [False, False], [True, True]])
OTHER_BOOLEANS = np.array([[True, True], [False, True], [False, True]])

INTEGER_UFUNCS = {
    "bitwise_and",
    "bitwise_or",
    "bitwise_xor",
    "left_shift",
    "right_shift",
    "invert",
    "floor_divide",
    "remainder",
}
BOOLEAN_UFUNCS = {"logical_and", "logical_or", "logical_xor", "logical_not"}


def operands_of(ufunc_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Two arrays whose type and values are in the domain of the ufunc."""
    if ufunc_name in INTEGER_UFUNCS:
        return INTEGERS, OTHER_INTEGERS
    if ufunc_name in BOOLEAN_UFUNCS:
        return BOOLEANS, OTHER_BOOLEANS
    if ufunc_name == "matmul":
        return FLOATS, OTHER_FLOATS.T
    if ufunc_name == "arccosh":
        return FLOATS + 1, OTHER_FLOATS
    return FLOATS, OTHER_FLOATS


@pytest.mark.parametrize("ufunc_name", sorted(ELEMENTWISE_FUNCTION_NAMES))
def test_ufunc_equals_numpy(ufunc_name, implementation):
    if ufunc_name == "nextafter" and implementation is pld.LAZY:
        pytest.skip("The lazy implementation has no `nextafter`.")
    ufunc = getattr(np, ufunc_name)
    first, second = operands_of(ufunc_name)
    labeled = [make_array(first, implementation)]
    if ufunc.nin == 2:
        if ufunc_name == "matmul":
            labeled.append(
                pld.from_values_and_labels(
                    second, [COLUMNS, ROWS], implementation=implementation
                )
            )
        else:
            labeled.append(make_array(second, implementation))
    plain = [first] if ufunc.nin == 1 else [first, second]
    assert_same(ufunc(*labeled), ufunc(*plain))


@pytest.mark.parametrize("ufunc_name", sorted(ELEMENTWISE_FUNCTION_NAMES))
def test_ufunc_names_polder_function(ufunc_name):
    assert ELEMENTWISE_FUNCTION_NAMES[ufunc_name] in pld.__all__
    assert isinstance(getattr(np, ufunc_name), np.ufunc)


@pytest.mark.parametrize("ufunc_name", sorted(REDUCTION_FUNCTION_NAMES))
@pytest.mark.parametrize("axis", [0, 1, None, (0, 1)])
def test_reduce_equals_numpy(ufunc_name, axis, implementation):
    ufunc = getattr(np, ufunc_name)
    data = BOOLEANS if ufunc_name.startswith("logical") else FLOATS
    labeled = make_array(data, implementation)
    assert_same(ufunc.reduce(labeled, axis=axis), ufunc.reduce(data, axis=axis))


@pytest.mark.parametrize("ufunc_name", sorted(REDUCTION_FUNCTION_NAMES))
def test_reduce_reduces_the_first_axis_by_default(ufunc_name, implementation):
    ufunc = getattr(np, ufunc_name)
    data = BOOLEANS if ufunc_name.startswith("logical") else FLOATS
    labeled = make_array(data, implementation)
    assert_same(ufunc.reduce(labeled), ufunc.reduce(data))


def test_reduce_keepdims(implementation):
    labeled = make_array(FLOATS, implementation)
    result = np.add.reduce(labeled, axis=1, keepdims=True)
    assert_same(result, np.add.reduce(FLOATS, axis=1, keepdims=True))


def test_reduction_names_are_polder_functions():
    for name in REDUCTION_FUNCTION_NAMES.values():
        assert name in pld.__all__


def test_binary_ufunc_aligns_shuffled_labels(implementation):
    first = make_array(FLOATS, implementation)
    order = np.array([2, 0, 1])
    shuffled = pld.from_values_and_labels(
        OTHER_FLOATS[order], [ROWS[order], COLUMNS], implementation=implementation
    )
    assert_same(np.add(first, shuffled), FLOATS + OTHER_FLOATS)


@pytest.mark.parametrize("scalar", [2, 2.0, np.float64(2), np.int8(2), np.array(2.0)])
def test_ufunc_scalar_operand(scalar, implementation):
    labeled = make_array(FLOATS, implementation)
    assert_same(np.multiply(scalar, labeled), 2 * FLOATS)
    assert_same(np.multiply(labeled, scalar), 2 * FLOATS)


def test_numpy_scalar_operator(implementation):
    labeled = make_array(FLOATS, implementation)
    assert_same(np.float64(2) * labeled, 2 * FLOATS)
    assert_same(np.int8(2) * labeled, 2 * FLOATS)
    assert_same(np.float64(2) - labeled, 2 - FLOATS)


def test_numpy_array_operand_raises(implementation):
    labeled = make_array(FLOATS, implementation)
    with pytest.raises(TypeError):
        np.ones((3, 2)) * labeled
    with pytest.raises(TypeError):
        labeled * np.ones((3, 2))
    with pytest.raises(TypeError):
        np.add(np.ones((3, 2)), labeled)


@pytest.mark.parametrize(
    "call",
    [
        lambda array: np.add(array, array, out=np.empty((3, 2))),
        lambda array: np.add(array, array, where=True),
        lambda array: np.add(array, array, dtype=np.float32),
        lambda array: np.add.accumulate(array),
        lambda array: np.add.outer(array, array),
        lambda array: np.add.reduce(array, dtype=np.float32),
        lambda array: np.add.reduce(array, initial=1.0),
        lambda array: np.divmod(array, array),
        lambda array: np.fmax(array, array),
    ],
    ids=[
        "out",
        "where",
        "dtype",
        "accumulate",
        "outer",
        "reduce dtype",
        "reduce initial",
        "two outputs",
        "unmapped ufunc",
    ],
)
def test_unsupported_ufunc_arguments_raise(call, implementation):
    with pytest.raises(TypeError):
        call(make_array(FLOATS, implementation))


# The calls of NumPy functions with the equivalent call on the values.
FUNCTION_CASES = {
    "sum": (lambda xp, a: xp.sum(a), FLOATS),
    "sum axis": (lambda xp, a: xp.sum(a, axis=1), FLOATS),
    "sum positional axis": (lambda xp, a: xp.sum(a, 0), FLOATS),
    "sum keepdims": (lambda xp, a: xp.sum(a, axis=0, keepdims=True), FLOATS),
    "sum dtype": (lambda xp, a: xp.sum(a, dtype=np.float32), FLOATS),
    "prod": (lambda xp, a: xp.prod(a, axis=0), FLOATS),
    "mean": (lambda xp, a: xp.mean(a, axis=1), FLOATS),
    "std": (lambda xp, a: xp.std(a, axis=0), FLOATS),
    "std ddof": (lambda xp, a: xp.std(a, axis=0, ddof=1), FLOATS),
    "std correction": (lambda xp, a: xp.std(a, axis=0, correction=1), FLOATS),
    "var": (lambda xp, a: xp.var(a, axis=1), FLOATS),
    "var ddof": (lambda xp, a: xp.var(a, ddof=1), FLOATS),
    "min": (lambda xp, a: xp.min(a, axis=0), FLOATS),
    "amin": (lambda xp, a: xp.amin(a, axis=0), FLOATS),
    "max": (lambda xp, a: xp.max(a), FLOATS),
    "amax": (lambda xp, a: xp.amax(a, axis=1), FLOATS),
    "all": (lambda xp, a: xp.all(a, axis=0), BOOLEANS),
    "any": (lambda xp, a: xp.any(a, axis=1), BOOLEANS),
    "argmin": (lambda xp, a: xp.argmin(a, axis=0), FLOATS),
    "argmax": (lambda xp, a: xp.argmax(a, axis=1), FLOATS),
    "count_nonzero": (lambda xp, a: xp.count_nonzero(a, axis=0), BOOLEANS),
    "cumsum": (lambda xp, a: xp.cumsum(a, axis=0), FLOATS),
    "cumprod": (lambda xp, a: xp.cumprod(a, axis=1), FLOATS),
    "cumulative_sum": (lambda xp, a: xp.cumulative_sum(a, axis=0), FLOATS),
    "cumulative_prod": (lambda xp, a: xp.cumulative_prod(a, axis=1), FLOATS),
    "diff": (lambda xp, a: xp.diff(a, axis=0), FLOATS),
    "diff n": (lambda xp, a: xp.diff(a, n=2, axis=0), FLOATS),
    "concatenate": (lambda xp, a: xp.concatenate([a, a]), FLOATS),
    "concatenate axis": (lambda xp, a: xp.concatenate([a, a], axis=0), FLOATS),
    "where": (lambda xp, a: xp.where(a > 0.4, a, 0.0), FLOATS),
    "clip": (lambda xp, a: xp.clip(a, 0.3, 0.6), FLOATS),
    "clip keywords": (lambda xp, a: xp.clip(a, min=0.3, max=0.6), FLOATS),
    "clip lower": (lambda xp, a: xp.clip(a, a_min=0.3, a_max=None), FLOATS),
    "transpose": (lambda xp, a: xp.transpose(a), FLOATS),
    "transpose axes": (lambda xp, a: xp.transpose(a, (1, 0)), FLOATS),
    "moveaxis": (lambda xp, a: xp.moveaxis(a, 0, 1), FLOATS),
    "expand_dims": (lambda xp, a: xp.expand_dims(a, 0), FLOATS),
    "flip": (lambda xp, a: xp.flip(a, axis=0), FLOATS),
    "roll": (lambda xp, a: xp.roll(a, 1, axis=0), FLOATS),
    "take": (lambda xp, a: xp.take(a, [2, 0], axis=0), FLOATS),
    "tensordot": (lambda xp, a: xp.tensordot(a, a, axes=([0], [0])), FLOATS),
    "astype": (lambda xp, a: xp.astype(a, np.float32), FLOATS),
    "zeros_like": (lambda xp, a: xp.zeros_like(a), FLOATS),
    "ones_like": (lambda xp, a: xp.ones_like(a, dtype=np.float32), FLOATS),
    "full_like": (lambda xp, a: xp.full_like(a, 3.0), FLOATS),
    "broadcast_arrays": (lambda xp, a: xp.broadcast_arrays(a, a), FLOATS),
    "unstack": (lambda xp, a: xp.unstack(a, axis=0), FLOATS),
    "real": (lambda xp, a: xp.real(a), FLOATS),
    "imag": (lambda xp, a: xp.imag(a), FLOATS),
    "round": (lambda xp, a: xp.round(a), FLOATS),
    "around": (lambda xp, a: xp.around(a), FLOATS),
}


@pytest.mark.parametrize("case", sorted(FUNCTION_CASES))
def test_function_equals_numpy(case, implementation):
    call, data = FUNCTION_CASES[case]
    if case in {"tensordot"} and implementation is pld.DEFERRED:
        pytest.skip("The comparison of the labels is not part of this test.")
    labeled = make_array(data, implementation)
    expected = call(np, data)
    assert_same(call(np, labeled), expected)


def test_squeeze(implementation):
    # An axis without labels has size 1 and can be removed.
    labeled = pld.from_values_and_labels(
        FLOATS[None], [None, ROWS, COLUMNS], implementation=implementation
    )
    assert_same(np.squeeze(labeled, axis=0), FLOATS)
    with pytest.raises(TypeError, match="axis"):
        np.squeeze(labeled)


def test_function_equals_polder_function(implementation):
    labeled = make_array(FLOATS, implementation)
    assert_same(np.sum(labeled, axis=1), pld.sum(labeled, axis=1))
    assert_same(np.std(labeled, ddof=1), pld.std(labeled, correction=1))
    assert_same(np.concatenate([labeled, labeled]), pld.concat([labeled, labeled]))


def test_function_names_are_polder_functions():
    """Each adapter calls polder functions that are in `polder.__all__`."""
    source = inspect.getsource(function_module)
    called = set(re.findall(r"_polder\(\)\.(\w+)", source))
    assert called
    assert called <= set(pld.__all__)
    # The adapters for `std`, `var` and the `*_like` functions look up their function.
    for name in ("std", "var", "zeros_like", "ones_like", "empty_like"):
        assert name in pld.__all__


def test_each_function_has_an_adapter():
    registered = {getattr(function, "__name__") for function in FUNCTION_ADAPTERS}
    expected = {
        "sum", "prod", "mean", "std", "var", "min", "max", "all", "any", "argmin",
        "argmax", "count_nonzero", "cumsum", "cumprod", "diff", "concatenate", "where",
        "clip", "transpose", "moveaxis", "expand_dims", "squeeze", "flip", "roll",
        "take", "tensordot", "zeros_like", "ones_like", "empty_like", "full_like",
        "broadcast_arrays", "real", "imag", "round",
    }  # fmt: skip
    assert expected <= registered


@pytest.mark.parametrize(
    "call",
    [
        lambda array: np.sum(array, out=np.empty(())),
        lambda array: np.sum(array, where=np.ones((3, 2), dtype=bool)),
        lambda array: np.sum(array, initial=1.0),
        lambda array: np.mean(array, dtype=np.float32),
        lambda array: np.std(array, ddof=1, correction=1),
        lambda array: np.concatenate([array, array], axis=None),
        lambda array: np.diff(array, prepend=0.0),
        lambda array: np.take(array, [0], axis=0, mode="clip"),
        lambda array: np.round(array, decimals=1),
        lambda array: np.zeros_like(array, order="C"),
        lambda array: np.where(array),
        lambda array: np.cumulative_sum(array, axis=0, include_initial=True),
    ],
    ids=[
        "sum out",
        "sum where",
        "sum initial",
        "mean dtype",
        "std ddof and correction",
        "concatenate flat",
        "diff prepend",
        "take mode",
        "round decimals",
        "zeros_like order",
        "where one argument",
        "cumulative_sum initial",
    ],
)
def test_unsupported_function_arguments_raise(call, implementation):
    with pytest.raises(TypeError):
        call(make_array(FLOATS, implementation))


@pytest.mark.parametrize(
    ("function", "alternative"),
    [
        (np.sort, "sort_by_labels"),
        (np.argsort, "np.argsort(array.values())"),
        (np.nonzero, "np.nonzero(array.values())"),
        (np.unique, "np.unique(array.values())"),
        (lambda array: np.reshape(array, (6,)), "pivot"),
        (np.ravel, "pivot"),
        (lambda array: np.cross(array, array), "np.cross(array.values())"),
    ],
)
def test_function_without_adapter_names_alternative(
    function, alternative, implementation
):
    labeled = make_array(FLOATS, implementation)
    with pytest.raises(TypeError, match="not supported") as error:
        function(labeled)
    assert alternative in str(error.value)


def test_numpy_function_on_other_types_returns_not_implemented():
    class Other:
        def __array_function__(self, func, types, args, kwargs):
            return "other"

    labeled = make_array(FLOATS, pld.EAGER)
    assert np.sum(cast(Any, Other())) == "other"
    assert np.concatenate([Other(), labeled]) == "other"


def test_asarray_raises(implementation):
    labeled = make_array(FLOATS, implementation)
    with pytest.raises(TypeError, match="values"):
        np.asarray(labeled)
    with pytest.raises(TypeError, match="values"):
        np.array(labeled)


def test_results_of_the_protocol_table(implementation):
    """The calls that returned wrong results without protocol methods."""
    labeled = make_array(FLOATS, implementation)
    with pytest.raises(TypeError):
        np.ones((3, 2)) * labeled
    assert_same(np.sum(labeled), pld.sum(labeled))
    assert not isinstance(np.sum(labeled), np.ndarray)
    with pytest.raises(TypeError):
        np.asarray(labeled)
    assert_same(np.sin(labeled), np.sin(FLOATS))
    assert_same(np.int8(2) * labeled, 2 * FLOATS)


def test_dispatch_under_jit():
    """Only the eager implementation is a JAX pytree."""
    labeled = pld.from_values_and_labels(
        jnp.asarray(FLOATS), [ROWS, COLUMNS], implementation=pld.EAGER
    )

    @jax.jit
    def compute(array):
        return np.sum(np.sin(array) * 2, axis=1)

    expected = np.sum(np.sin(FLOATS) * 2, axis=1)
    np.testing.assert_allclose(
        np.asarray(compute(labeled).values()), expected, rtol=1e-6
    )


def test_dispatch_adds_no_join_to_lazy_arrays():
    first = make_array(FLOATS, pld.LAZY)
    second = make_array(OTHER_FLOATS, pld.LAZY)
    direct = pld.add(first, second)
    dispatched = np.add(first, second)
    assert (
        direct._values.to_native().explain() == dispatched._values.to_native().explain()
    )
    direct_sum = pld.sum(first, axis=0)
    dispatched_sum = np.sum(first, axis=0)
    assert (
        direct_sum._values.to_native().explain()
        == dispatched_sum._values.to_native().explain()
    )
