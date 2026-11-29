"""Tests for the indexing, the comparison, the matrix product and the native expressions
of lazy arrays."""

from __future__ import annotations

import subprocess
import sys

import narwhals as nw
import numpy as np
import polars as pl
import pytest

import polder as pld
from polder.exceptions import LabelAlignmentError, UnlabeledAxisError
from polder.lazy.native import _MODULES as native_modules
from polder.protocols.implementations import LAZY


def _labels(name, size):
    return pl.DataFrame({name: np.arange(size)})


def _lazy(values, *frames, **kwargs):
    return pld.from_values_and_labels(
        np.asarray(values), list(frames), implementation=LAZY, **kwargs
    )


@pytest.fixture(params=[False, True], ids=["lazy-frames", "eager-frames"])
def evaluation(request):
    """Run a test with lazy frames and with the eager evaluation setting."""
    with pld.config.use_eager_evaluation_for_lazy_arrays(request.param):
        yield request.param


# Indexing ------------------------------------------------------------------------

VALUES = np.arange(60.0).reshape(3, 4, 5)
LABEL_FRAMES = [
    pl.DataFrame({"a": [0, 1, 2], "group": ["x", "x", "y"]}),
    pl.DataFrame({"b": np.arange(4)}),
    pl.DataFrame({"c": np.arange(5)}),
]

INDICES = {
    "integer": 1,
    "negative integer": -1,
    "slice": slice(1, 3),
    "slice with a negative start": slice(-2, None),
    "slice with a step": slice(None, None, 2),
    "reversed slice": slice(None, None, -1),
    "reversed slice with a step and a bound": slice(10, 0, -2),
    "integer array": np.array([2, 0]),
    "boolean array": np.array([True, False, True]),
    "None": (None, 1),
    "several axes": (1, slice(1, None), np.array([4, 0])),
    "ellipsis": (Ellipsis, 2),
    "mapping that keeps a column": {"a": 1},
    "mapping on a column that is not unique": {"group": "x"},
    "expression": nw.col("a") > 0,
    "all integers": (0, 1, 2),
    "integer and None": (0, None),
    "repeated positions": np.array([1, 1]),
    "mapping that removes the axis": ({"a": 2, "group": "y"},),
}


@pytest.mark.parametrize("index", INDICES.values(), ids=INDICES.keys())
def test_indexing_equals_the_eager_implementation(index, evaluation):
    eager = pld.from_values_and_labels(VALUES, LABEL_FRAMES)
    lazy = _lazy(VALUES, *LABEL_FRAMES)
    expected, result = eager[index], lazy[index]
    assert result.shape() == tuple(expected.shape())
    np.testing.assert_array_equal(result.values(), expected.values())
    for lazy_frame, eager_frame in zip(result.labels(), expected.labels(), strict=True):
        assert (lazy_frame is None) == (eager_frame is None)
        if lazy_frame is not None and eager_frame is not None:
            assert lazy_frame.to_native().equals(eager_frame.to_native())


def test_indexing_with_negative_positions_in_an_array(evaluation):
    lazy = _lazy(VALUES, *LABEL_FRAMES)
    np.testing.assert_array_equal(
        lazy[:, np.array([-1, 0])].values(), VALUES[:, [-1, 0]]
    )


def test_indexing_keeps_the_checks_of_the_array():
    left = _lazy([1.0, 2.0, 3.0], _labels("a", 3))
    right = _lazy([1.0, 2.0, 3.0], pl.DataFrame({"a": [0, 1, 9]}))
    with pytest.raises(LabelAlignmentError):
        (left + right)[1:].values()


@pytest.mark.parametrize("index", [7, -9, np.array([9])], ids=str)
def test_indexing_outside_of_the_axis_raises_when_computed(index, evaluation):
    result = _lazy(VALUES, *LABEL_FRAMES)[index]
    with pytest.raises(IndexError, match="outside"):
        result.values()


def test_a_mapping_without_a_match_raises_when_computed():
    lazy = _lazy(VALUES, *LABEL_FRAMES)
    with pytest.raises(ValueError, match="exactly one row"):
        lazy[{"a": 9, "group": "x"}].values()


def test_a_boolean_index_of_the_wrong_length_raises_when_computed():
    lazy = _lazy(np.arange(3.0), _labels("a", 3))
    with pytest.raises(IndexError, match="as many entries"):
        lazy[np.array([True, False])].values()


def test_indexing_errors_that_do_not_depend_on_data():
    lazy = _lazy(np.ones((2, 3)), None, _labels("b", 3))
    with pytest.raises(IndexError, match="Too many indices"):
        lazy[0, 0, 0]
    with pytest.raises(UnlabeledAxisError):
        lazy[{"a": 1}]
    with pytest.raises(UnlabeledAxisError):
        lazy[1:]
    with pytest.raises(ValueError, match="zero"):
        lazy[:, ::0]


def test_indexing_a_zero_dimensional_array_with_none(evaluation):
    array = pld.from_values_and_labels(np.array(2.0), [], implementation=LAZY)
    result = array[None]
    assert result.shape() == (1,)
    np.testing.assert_array_equal(result.values(), [2.0])
    assert result[0].shape() == ()


def test_the_shape_of_an_indexed_array_does_not_collect_the_values(monkeypatch):
    lazy = _lazy(VALUES, *LABEL_FRAMES)
    result = lazy[1:, {"b": 2}]
    collected = []
    original = nw.LazyFrame.collect

    def collect(self, *args, **kwargs):
        frame = original(self, *args, **kwargs)
        collected.append(frame.columns)
        return frame

    monkeypatch.setattr(nw.LazyFrame, "collect", collect)
    assert result.shape() == (2, 5)
    assert all("value" not in columns for columns in collected)


# Comparison ----------------------------------------------------------------------


def test_equals_compares_labels_values_and_shape(evaluation):
    array = _lazy([1.0, 2.0, np.nan], _labels("a", 3))
    assert array.equals(_lazy([1.0, 2.0, np.nan], _labels("a", 3)))
    assert array.equals(array)
    assert not array.equals(_lazy([1.0, 2.0, 3.0], _labels("a", 3)))
    assert not array.equals(_lazy([1.0, 2.0], _labels("a", 2)))
    assert not array.equals(_lazy([1.0, 2.0, np.nan], _labels("other", 3)))
    assert not array.equals(_lazy([1.0, 2.0, np.nan], pl.DataFrame({"a": [0, 1, 5]})))
    assert not array.equals(_lazy([[1.0, 2.0, np.nan]], None, _labels("a", 3)))


def test_equals_has_no_collect_when_the_structure_differs(monkeypatch):
    array = _lazy([1.0, 2.0, 3.0], _labels("a", 3))
    monkeypatch.setattr(
        nw.LazyFrame, "collect", lambda *_: pytest.fail("The frame was collected.")
    )
    assert not array.equals(_lazy([1.0, 2.0, 3.0], _labels("b", 3)))
    assert not array.equals(_lazy(np.ones((3, 1)), _labels("a", 3), None))


def test_equals_collects_one_time(monkeypatch):
    array = _lazy([1.0, 2.0, 3.0], _labels("a", 3))
    other = _lazy([1.0, 2.0, 3.0], _labels("a", 3))
    calls = []
    original = nw.LazyFrame.collect

    def collect(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(nw.LazyFrame, "collect", collect)
    assert array.equals(other)
    assert len(calls) == 1


def test_equals_raises_for_an_array_with_a_failed_check():
    left = _lazy([1.0, 2.0, 3.0], _labels("a", 3))
    right = _lazy([1.0, 2.0, 3.0], pl.DataFrame({"a": [0, 1, 9]}))
    with pytest.raises(LabelAlignmentError):
        (left + right).equals(left)


def test_equals_treats_null_labels_as_equal():
    frame = pl.DataFrame({"a": [0, None, 2]})
    values = np.array([1.0, 2.0, 3.0])
    assert _lazy(values, frame).equals(_lazy(values, frame.clone()))


def test_equals_of_zero_dimensional_arrays():
    array = pld.from_values_and_labels(np.array(1.0), [], implementation=LAZY)
    assert array.equals(array + 0.0)
    assert not array.equals(array + 1.0)


# Matrix product ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("left_shape", "left_names", "right_shape", "right_names"),
    [
        ((2, 3), "ab", (3, 4), "bc"),
        ((3,), "b", (3, 4), "bc"),
        ((2, 3), "ab", (3,), "b"),
        ((3,), "b", (3,), "b"),
        ((2, 2, 3), "sab", (2, 3, 4), "sbc"),
        ((2, 3), "ab", (5, 3, 4), "sbc"),
        ((2, 3), "ab", (1, 3, 4), [None, "b", "c"]),
    ],
    ids=str,
)
def test_matmul_equals_numpy(
    left_shape, left_names, right_shape, right_names, evaluation
):
    rng = np.random.default_rng(0)
    left_values = rng.integers(0, 5, left_shape).astype(float)
    right_values = rng.integers(0, 5, right_shape).astype(float)

    def frames(shape, names):
        return [
            _labels(name, size) if name else None
            for name, size in zip(names, shape, strict=True)
        ]

    left = _lazy(left_values, *frames(left_shape, left_names))
    right = _lazy(right_values, *frames(right_shape, right_names))
    result = left @ right
    expected = np.matmul(left_values, right_values)
    assert result.shape() == expected.shape
    np.testing.assert_allclose(result.values(), expected)


def test_matmul_aligns_the_contracted_axis_and_keeps_the_data_type():
    left = _lazy(
        np.arange(6, dtype=np.int32).reshape(2, 3), _labels("a", 2), _labels("b", 3)
    )
    right = _lazy(
        np.arange(12, dtype=np.int32).reshape(3, 4),
        pl.DataFrame({"b": [2, 0, 1]}),
        _labels("c", 4),
    )
    result = pld.matmul(left, right)
    eager_left = pld.convert(left, implementation=pld.EAGER)
    eager_right = pld.convert(right, implementation=pld.EAGER)
    expected = pld.matmul(eager_left, eager_right).values()
    np.testing.assert_array_equal(result.values(), expected)
    assert result.values().dtype == expected.dtype


def test_matmul_with_different_contracted_labels_raises_when_computed():
    left = _lazy(np.ones((2, 3)), _labels("a", 2), _labels("b", 3))
    right = _lazy(np.ones((3, 2)), pl.DataFrame({"b": [0, 1, 9]}), _labels("c", 2))
    with pytest.raises(LabelAlignmentError):
        (left @ right).values()


def test_matmul_with_a_scalar_is_not_implemented():
    array = _lazy(np.ones((2, 2)), _labels("a", 2), _labels("b", 2))
    with pytest.raises(TypeError):
        array @ 2.0


# Native expressions --------------------------------------------------------------

UNIT = np.array([-0.9, -0.1, 0.0, 0.3, 0.9])
WIDE = np.array([-2.5, -0.5, 0.0, 1e-9, 0.5, 2.5, np.inf, -np.inf, np.nan])
SPECIAL = {
    "acos": UNIT,
    "asin": UNIT,
    "atan": WIDE,
    "acosh": np.array([1.0, 1.5, 2.0, 10.0]),
    "asinh": WIDE,
    "atanh": UNIT,
    "sinh": UNIT * 5,
    "cosh": UNIT * 5,
    "tanh": WIDE,
    "tan": WIDE[:-3],
    "log1p": np.array([-0.5, 1e-12, 0.0, 3.0, np.inf]),
    "expm1": np.array([-50.0, -1e-12, 0.0, 1e-9, 3.0, 800.0, -np.inf]),
    "sign": WIDE,
    "trunc": WIDE,
    "isinf": WIDE,
    "conj": WIDE,
    "real": WIDE,
    "imag": WIDE,
}


@pytest.mark.parametrize("backend", [None, "duckdb"])
@pytest.mark.parametrize("name", SPECIAL)
def test_native_functions_equal_the_eager_functions(name, backend):
    if backend is not None:
        pytest.importorskip(backend)
    values = SPECIAL[name]
    labels = _labels("a", len(values))
    lazy = _lazy(values, labels, lazy_backend=backend)
    eager = pld.from_values_and_labels(values, [labels])
    with np.errstate(all="ignore"):
        expected = getattr(pld, name)(eager).values()
    result = getattr(pld, name)(lazy).values()
    assert result.dtype == expected.dtype
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=0)


def test_duckdb_raises_its_own_error_for_the_tangent_of_infinity():
    pytest.importorskip("duckdb")
    lazy = _lazy(np.array([np.inf]), _labels("a", 1), lazy_backend="duckdb")
    with pytest.raises(Exception, match="out of range"):
        pld.tan(lazy).values()


def test_integer_values_have_the_numpy_data_type_for_sign_and_trunc(evaluation):
    values = np.array([-3, 0, 4], dtype=np.int16)
    lazy = _lazy(values, _labels("a", 3))
    for function, reference in ((pld.sign, np.sign), (pld.trunc, np.trunc)):
        result = function(lazy).values()
        assert result.dtype == reference(values).dtype
        np.testing.assert_array_equal(result, reference(values))


def test_a_backend_without_a_native_function_raises_not_implemented(monkeypatch):
    pytest.importorskip("pandas")
    # Remove the native module of pandas, to get a backend without native expressions.
    monkeypatch.delitem(native_modules, nw.Implementation.PANDAS)
    labels = [nw.from_native(__import__("pandas").DataFrame({"a": np.arange(3)}))]
    with pld.config.use_eager_evaluation_for_lazy_arrays(True):
        array = pld.from_values_and_labels(
            np.ones(3), [frame.to_native() for frame in labels], implementation=LAZY
        )
        with pytest.raises(NotImplementedError, match="convert"):
            pld.tan(array)
        # The functions with a derived form still work.
        np.testing.assert_allclose(pld.expm1(array).values(), np.expm1(np.ones(3)))


def test_importing_polder_imports_no_native_module():
    code = (
        "import sys, polder\n"
        "assert not any(name.startswith('polder.lazy.native.') for name in sys.modules)\n"
        "assert 'duckdb' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
