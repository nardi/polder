"""Tests for the accessors, the scalar conversions and the functions that change the type
of an array."""

from __future__ import annotations

import operator

import jax
import jax.numpy as jnp
import narwhals as nw
import numpy as np
import polars as pl
import pytest

import polder as pld
from polder.lazy.dtypes import narwhals_dtype, numpy_dtype
from polder.protocols.implementations import EAGER, LAZY

from ..utils import ValueArrayType, cast_value_array

LABELS = [pl.DataFrame({"x": [0, 1, 2]}), pl.DataFrame({"y": [10, 20]})]


def _array(value_array_type=ValueArrayType.NUMPY, implementation=EAGER, dtype=float):
    values = cast_value_array(np.arange(6, dtype=dtype).reshape(3, 2), value_array_type)
    return pld.from_values_and_labels(values, LABELS, implementation=implementation)


@pytest.fixture(params=[EAGER, LAZY])
def implementation(request):
    return request.param


def _supported(value_array_type, implementation):
    if implementation == LAZY and value_array_type != ValueArrayType.NUMPY:
        pytest.skip("Lazy arrays convert their values to NumPy.")


def test_accessors(value_array_type, implementation):
    _supported(value_array_type, implementation)
    array = _array(value_array_type, implementation)
    assert array.ndim == 2
    assert array.shape() == (3, 2)
    assert array.size() == 6
    # JAX has 32-bit floats by default, so the expected type is the type of the values.
    assert array.dtype() == array.values().dtype


def test_device_of_the_values():
    assert _array().device == "cpu"
    assert _array(implementation=LAZY).device == "cpu"
    strict = _array(ValueArrayType.STRICT)
    assert strict.device == strict.values().device


def test_accessors_under_jit():
    seen = {}

    @jax.jit
    def function(array):
        seen["ndim"] = array.ndim
        seen["device"] = array.device
        seen["size"] = array.size()
        return array

    function(_array(ValueArrayType.JAX))
    assert seen == {"ndim": 2, "device": None, "size": 6}


def test_lazy_accessors_do_not_collect(monkeypatch):
    array = _array(implementation=LAZY)
    collects = {"count": 0}
    original = nw.LazyFrame.collect

    def counting_collect(self, *args, **kwargs):
        collects["count"] += 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(nw.LazyFrame, "collect", counting_collect)
    assert array.ndim == 2
    assert array.device == "cpu"
    assert array.dtype() == np.dtype(float)
    assert collects["count"] == 0


@pytest.mark.parametrize("dtype", [np.int8, np.int64, np.float32, np.float64, np.bool_])
def test_lazy_dtype(dtype):
    values = np.ones((3, 2), dtype=dtype)
    array = pld.from_values_and_labels(values, LABELS, implementation=LAZY)
    assert array.dtype() == np.dtype(dtype)


def test_dtype_table_round_trip():
    for dtype in (
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.float32,
        np.bool_,
    ):
        assert numpy_dtype(narwhals_dtype(dtype)) == np.dtype(dtype)
    assert narwhals_dtype("float32") == nw.Float32


def test_dtype_table_rejects_other_types():
    with pytest.raises(TypeError):
        numpy_dtype(nw.String())
    with pytest.raises(TypeError):
        narwhals_dtype(np.complex128)


def test_transpose(value_array_type, implementation):
    _supported(value_array_type, implementation)
    array = _array(value_array_type, implementation)
    result = array.T
    assert result.shape() == (2, 3)
    np.testing.assert_array_equal(
        np.asarray(result.values()), np.arange(6.0).reshape(3, 2).T
    )
    assert result.labels(0).columns == ["y"]
    assert result.labels(1).columns == ["x"]
    assert array.T.T.equals(array) if implementation == EAGER else True


def test_swap_of_the_last_two_axes(implementation):
    values = np.arange(24.0).reshape(2, 3, 4)
    labels = [
        pl.DataFrame({"a": [0, 1]}),
        pl.DataFrame({"b": [0, 1, 2]}),
        pl.DataFrame({"c": [0, 1, 2, 3]}),
    ]
    array = pld.from_values_and_labels(values, labels, implementation=implementation)
    result = array.mT
    assert result.shape() == (2, 4, 3)
    np.testing.assert_array_equal(result.values(), np.swapaxes(values, -1, -2))
    assert [frame.columns for frame in result.labels()] == [["a"], ["c"], ["b"]]


def test_transpose_needs_two_dimensions(implementation):
    vector = pld.from_values_and_labels(
        np.arange(3.0), [LABELS[0]], implementation=implementation
    )
    with pytest.raises(ValueError, match="2 dimensions"):
        vector.T
    with pytest.raises(ValueError, match="at least 2 dimensions"):
        vector.mT
    cube = pld.from_values_and_labels(
        np.zeros((1, 3, 2)),
        [None, *LABELS],
        implementation=implementation,
    )
    with pytest.raises(ValueError, match="2 dimensions"):
        cube.T


def test_lazy_transpose_is_equal_to_the_eager_transpose():
    eager = _array()
    lazy = _array(implementation=LAZY)
    eager_result = eager.T
    lazy_result = pld.convert(lazy.T, implementation=EAGER)
    assert lazy_result.equals(eager_result)


def _scalar_array(value_array_type, value=3.0, implementation=EAGER):
    values = cast_value_array(np.asarray(value), value_array_type)
    return pld.from_values_and_labels(values, [], implementation=implementation)


def test_scalar_conversions(value_array_type):
    array = _scalar_array(value_array_type, 3.0)
    assert float(array) == 3.0
    assert int(array) == 3
    assert complex(array) == 3 + 0j
    assert bool(array) is True
    assert bool(_scalar_array(value_array_type, 0.0)) is False


def test_index_conversion(value_array_type):
    array = _scalar_array(value_array_type, np.int64(2))
    assert operator.index(array) == 2
    assert [10, 20, 30][array] == 30


@pytest.mark.parametrize("function", [bool, int, float, complex, operator.index])
def test_scalar_conversions_need_zero_dimensions(function, implementation):
    array = _array(implementation=implementation)
    with pytest.raises(TypeError, match="0 dimensions"):
        function(array)


@pytest.mark.parametrize("function", [bool, int, float, complex, operator.index])
def test_scalar_conversions_raise_under_jit(function):
    array = _scalar_array(ValueArrayType.JAX, jnp.int32(2))
    with pytest.raises(TypeError):
        jax.jit(lambda a: function(a))(array)


def test_astype(value_array_type):
    array = _array(value_array_type, dtype=np.int64)
    xp = array.array_namespace
    result = pld.astype(array, xp.float32)
    assert np.asarray(result.values()).dtype == np.float32
    assert result.labels() == array.labels()
    # Without a copy, an array that has the data type is returned with the same values.
    same = pld.astype(array, array.values().dtype, copy=False)
    np.testing.assert_array_equal(np.asarray(same.values()), np.asarray(array.values()))


@pytest.mark.parametrize("dtype", [np.int8, np.float32])
def test_like_functions_accept_a_data_type(dtype):
    array = _array()
    for function in (pld.zeros_like, pld.ones_like, pld.empty_like):
        assert function(array, dtype=dtype).values().dtype == np.dtype(dtype)
    assert pld.full_like(array, 7, dtype=dtype).values().dtype == np.dtype(dtype)


def test_like_functions_keep_the_label_objects():
    array = _array()
    assert pld.zeros_like(array)._labels is array._labels
    assert pld.astype(array, np.float32)._labels is array._labels
    assert array.T.T.labels(0) is array.labels(0)


@pytest.mark.parametrize(
    "function",
    [
        lambda a: pld.astype(a, np.float32),
        lambda a: pld.to_device(a, "cpu"),
        pld.zeros_like,
        pld.ones_like,
        pld.empty_like,
        lambda a: pld.full_like(a, 1.0),
    ],
)
def test_lazy_arrays_have_no_implementation_yet(function):
    with pytest.raises(NotImplementedError, match="LazyFrameLabeledArray"):
        function(_array(implementation=LAZY))
