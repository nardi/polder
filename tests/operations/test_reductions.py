"""Tests for the reductions with an `over` argument, the empty and NaN cases, and the
helpers of the reductions."""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import narwhals as nw
import numpy as np
import polars as pl
import pytest

import polder as pld
from polder.eager.groups import group_labels
from polder.eager.scatter import MAX_PADDING_FACTOR, scatter_reduce
from polder.exceptions import UnlabeledAxisError
from polder.utils.axis import normalize_axes

from ..utils import ValueArrayType, cast_value_array

_NUMPY_FUNCTIONS = {
    "sum": np.sum,
    "prod": np.prod,
    "mean": np.mean,
    "min": np.min,
    "max": np.max,
    "std": np.std,
    "var": np.var,
    "all": np.all,
    "any": np.any,
    "count_nonzero": np.count_nonzero,
}
_BOOLEAN = {"all", "any"}


def _values_for(name: str, shape: tuple[int, ...]) -> np.ndarray:
    rng = np.random.default_rng(1)
    if name in _BOOLEAN:
        return rng.integers(0, 2, shape).astype(bool)
    if name == "prod":
        return rng.uniform(0.5, 1.5, shape)
    return rng.uniform(-3.0, 3.0, shape)


def _grouped_labels(groups: list[str], members: list[int]) -> pl.DataFrame:
    return pl.DataFrame({"g": groups, "m": members})


def _reference(values: np.ndarray, groups: list[str], name: str) -> np.ndarray:
    """The reduction of the rows of each group, in the order of the first appearance."""
    order = list(dict.fromkeys(groups))
    function = _NUMPY_FUNCTIONS[name]
    index = np.array(groups)
    return np.stack([function(values[index == group], axis=0) for group in order])


@pytest.mark.parametrize("name", list(_NUMPY_FUNCTIONS))
@pytest.mark.parametrize(
    "groups",
    [
        ["a", "a", "a", "b", "b", "b"],
        ["b", "a", "c", "a", "b", "a", "c", "a"],
        ["x", "y", "z"],
    ],
    ids=["equal", "uneven and shuffled", "singletons"],
)
def test_reduction_over_label_columns(name, groups, value_array_type):
    n = len(groups)
    values = _values_for(name, (n, 3))
    labels = [
        _grouped_labels(groups, list(range(n))),
        pl.DataFrame({"t": [0, 1, 2]}),
    ]
    array = pld.from_values_and_labels(
        cast_value_array(values, value_array_type), labels
    )
    result = getattr(pld, name)(array, over={0: ["m"]})
    expected = _reference(values, groups, name)
    np.testing.assert_allclose(
        np.asarray(result.values()), expected, rtol=1e-4, atol=1e-5
    )
    assert result.labels(0)["g"].to_list() == list(dict.fromkeys(groups))
    assert result.labels(0).columns == ["g"]
    assert result.labels(1) is labels[1] or result.labels(1).columns == ["t"]
    assert isinstance(result.values(), value_array_type.value)


@pytest.mark.parametrize("name", list(_NUMPY_FUNCTIONS))
def test_reduction_over_is_equal_to_pivot_followed_by_a_reduction(name):
    groups = ["a"] * 4 + ["b"] * 4 + ["c"] * 4
    members = [0, 1, 2, 3] * 3
    values = _values_for(name, (12, 2))
    labels = [_grouped_labels(groups, members), pl.DataFrame({"t": [0, 1]})]
    array = pld.from_values_and_labels(values, labels)
    over = getattr(pld, name)(array, over={0: ["m"]})
    pivoted = array.pivot(axis_labels_to_pivot={0: ["m"]})
    reduced = getattr(pld, name)(pivoted, axis=1)
    np.testing.assert_allclose(
        np.asarray(over.values()), np.asarray(reduced.values()), rtol=1e-6
    )
    assert over.labels(0)["g"].to_list() == reduced.labels(0)["g"].to_list()


def test_reduction_over_along_another_axis():
    values = np.arange(24.0).reshape(2, 6, 2)
    labels = [
        pl.DataFrame({"a": [0, 1]}),
        _grouped_labels(["x", "y", "x", "y", "x", "z"], list(range(6))),
        pl.DataFrame({"c": [0, 1]}),
    ]
    array = pld.from_values_and_labels(values, labels)
    result = pld.sum(array, over={1: ["m"]})
    index = np.array(["x", "y", "x", "y", "x", "z"])
    expected = np.stack([values[:, index == g, :].sum(axis=1) for g in "xyz"], axis=1)
    np.testing.assert_array_equal(result.values(), expected)
    assert result.shape() == (2, 3, 2)
    first_labels = result.labels(0)
    assert first_labels is not None and first_labels.columns == ["a"]


def test_reduction_over_all_columns_is_a_reduction_over_the_axis():
    values = np.arange(12.0).reshape(4, 3)
    labels = [
        _grouped_labels(["a", "a", "b", "b"], [0, 1, 0, 1]),
        pl.DataFrame({"t": [0, 1, 2]}),
    ]
    array = pld.from_values_and_labels(values, labels)
    over = pld.sum(array, over={0: ["g", "m"]})
    axis = pld.sum(array, axis=0)
    assert over.equals(axis)


def test_reduction_over_with_jit():
    groups = ["a", "b", "a", "c", "b", "a"]
    values = np.arange(12.0).reshape(6, 2)
    labels = [_grouped_labels(groups, list(range(6))), pl.DataFrame({"t": [0, 1]})]
    array = pld.from_values_and_labels(jnp.asarray(values), labels)
    for name in ("sum", "mean", "max", "std"):
        function = jax.jit(lambda a, name=name: getattr(pld, name)(a, over={0: ["m"]}))
        result = function(array)
        np.testing.assert_allclose(
            result.values(), _reference(values, groups, name), rtol=1e-5
        )


def test_reduction_over_errors():
    labels = [
        _grouped_labels(["a", "a", "b"], [0, 1, 0]),
        pl.DataFrame({"t": [0, 1]}),
    ]
    array = pld.from_values_and_labels(np.ones((3, 2)), labels)
    with pytest.raises(ValueError, match="exclude each other"):
        pld.sum(array, axis=0, over={0: ["m"]})
    with pytest.raises(ValueError, match="keepdims"):
        pld.sum(array, keepdims=True, over={0: ["m"]})
    with pytest.raises(ValueError, match="not in the labels"):
        pld.sum(array, over={0: ["unknown"]})
    with pytest.raises(ValueError, match="one axis"):
        pld.sum(array, over={0: ["m"], 1: ["t"]})
    with pytest.raises(TypeError):
        pld.argmin(array, over={0: ["m"]})  # ty: ignore[unknown-argument]
    unlabeled = pld.from_values_and_labels(np.ones((1, 2)), [None, labels[1]])
    with pytest.raises(UnlabeledAxisError):
        pld.sum(unlabeled, over={0: ["m"]})
    with pytest.raises(IndexError):
        pld.sum(array, over={5: ["m"]})


def test_the_padded_form_rejects_groups_that_are_too_uneven():
    # One large group and many singleton groups make a padded matrix with one row of the
    # size of the large group for each group.
    many = [f"g{i}" for i in range(MAX_PADDING_FACTOR * 50)]
    skewed = ["big"] * 50 + many
    labels = [_grouped_labels(skewed, list(range(len(skewed))))]
    values = np.ones(len(skewed))
    strict = pld.from_values_and_labels(
        cast_value_array(values, ValueArrayType.STRICT), labels
    )
    with pytest.raises(ValueError, match="too uneven"):
        pld.sum(strict, over={0: ["m"]})
    # NumPy and JAX use a scatter and have no limit.
    numpy_array = pld.from_values_and_labels(values, labels)
    assert pld.sum(numpy_array, over={0: ["m"]}).shape() == (len(many) + 1,)


@pytest.mark.parametrize("operation", ["sum", "prod", "min", "max"])
@pytest.mark.parametrize("dtype", [np.int8, np.int32, np.float32, np.float64])
@pytest.mark.parametrize("axis", [0, 1])
def test_all_scatter_forms_agree(operation, dtype, axis):
    rng = np.random.default_rng(0)
    values = rng.integers(1, 4, (8, 6)).astype(dtype)
    codes = rng.integers(0, 3, values.shape[axis])
    codes[:3] = [0, 1, 2]
    results = {}
    for array_type in (ValueArrayType.NUMPY, ValueArrayType.JAX, ValueArrayType.STRICT):
        array = cast_value_array(values, array_type)
        xp = pld.from_values_and_labels(
            array,
            [pl.DataFrame({"i": np.arange(8)}), pl.DataFrame({"j": np.arange(6)})],
        ).array_namespace
        results[array_type] = np.asarray(
            scatter_reduce(xp, operation, array, axis, codes, 3)
        )
    reference = results[ValueArrayType.NUMPY]
    np.testing.assert_allclose(results[ValueArrayType.JAX], reference, rtol=1e-4)
    np.testing.assert_allclose(results[ValueArrayType.STRICT], reference, rtol=1e-4)
    expected = np.stack(
        [
            getattr(np, operation)(
                np.take(values, np.flatnonzero(codes == g), axis=axis), axis=axis
            )
            for g in range(3)
        ],
        axis=axis,
    )
    np.testing.assert_allclose(reference, expected, rtol=1e-4)


def test_group_labels_keep_the_order_of_first_appearance():
    frame = nw.from_native(_grouped_labels(["b", "a", "b", "c", "a"], [0, 1, 2, 3, 4]))
    groups = group_labels(frame, ["m"])
    assert groups.codes.tolist() == [0, 1, 0, 2, 1]
    assert groups.n_groups == 3
    assert groups.labels is not None
    assert groups.labels["g"].to_list() == ["b", "a", "c"]


def test_group_labels_do_not_depend_on_the_join_row_order(monkeypatch):
    original = nw.DataFrame.join

    def reversed_join(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        return result.sort("__row", descending=True)

    monkeypatch.setattr(nw.DataFrame, "join", reversed_join)
    frame = nw.from_native(_grouped_labels(["b", "a", "b", "c", "a"], [0, 1, 2, 3, 4]))
    assert group_labels(frame, ["m"]).codes.tolist() == [0, 1, 0, 2, 1]


def test_group_labels_reject_null_values():
    frame = nw.from_native(pl.DataFrame({"g": ["a", None], "m": [0, 1]}))
    with pytest.raises(ValueError, match="null"):
        group_labels(frame, ["m"])


def test_group_labels_without_remaining_columns_form_one_group():
    frame = nw.from_native(_grouped_labels(["b", "a"], [0, 1]))
    groups = group_labels(frame, ["g", "m"])
    assert groups.n_groups == 1 and groups.labels is None
    assert groups.codes.tolist() == [0, 0]


@pytest.mark.parametrize(
    "axis, ndim, expected",
    [
        (None, 3, (0, 1, 2)),
        (1, 3, (1,)),
        (-1, 3, (2,)),
        ((2, 0), 3, (0, 2)),
        (None, 0, ()),
    ],
)
def test_normalize_axes(axis, ndim, expected):
    assert normalize_axes(axis, ndim) == expected


def test_normalize_axes_rejects_a_repeated_or_missing_axis():
    with pytest.raises(ValueError, match="repeated"):
        normalize_axes((0, -3), 3)
    with pytest.raises(IndexError):
        normalize_axes((0, 3), 3)


def _empty_array(value_array_type):
    labels = [
        pl.DataFrame({"id": np.array([], dtype=np.int64)}),
        pl.DataFrame({"t": [0, 1]}),
    ]
    values = cast_value_array(np.zeros((0, 2)), value_array_type)
    return pld.from_values_and_labels(values, labels)


@pytest.mark.parametrize("name", ["sum", "prod", "count_nonzero", "all", "any"])
def test_reduction_over_an_axis_of_size_zero(name, value_array_type):
    array = _empty_array(value_array_type)
    result = getattr(pld, name)(array, axis=0)
    expected = _NUMPY_FUNCTIONS[name](np.zeros((0, 2)), axis=0)
    np.testing.assert_array_equal(np.asarray(result.values()), expected)
    assert result.shape() == (2,)


@pytest.mark.parametrize("name", ["min", "max"])
def test_minimum_and_maximum_over_an_axis_of_size_zero_raise(name):
    with pytest.raises(ValueError):
        getattr(pld, name)(_empty_array(ValueArrayType.NUMPY), axis=0)


@pytest.mark.parametrize("name", ["sum", "prod", "mean", "min", "max", "std", "var"])
def test_reductions_propagate_nan(name, value_array_type):
    values = np.array([[1.0, np.nan], [2.0, 3.0], [4.0, 5.0]])
    labels = [pl.DataFrame({"i": [0, 1, 2]}), pl.DataFrame({"t": [0, 1]})]
    array = pld.from_values_and_labels(
        cast_value_array(values, value_array_type), labels
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = _NUMPY_FUNCTIONS[name](values, axis=0)
        result = getattr(pld, name)(array, axis=0)
    np.testing.assert_allclose(np.asarray(result.values()), expected, rtol=1e-5)


def test_argmin_and_argmax_return_the_first_position_of_equal_entries():
    array = pld.from_values_and_labels(
        np.array([2.0, 1.0, 1.0, 3.0, 3.0]), [pl.DataFrame({"i": np.arange(5)})]
    )
    assert int(pld.argmin(array)) == 1
    assert int(pld.argmax(array)) == 3


def test_position_functions_and_cumulative_functions_need_an_axis_for_many_dimensions():
    array = pld.from_values_and_labels(
        np.ones((2, 2)), [pl.DataFrame({"a": [0, 1]}), pl.DataFrame({"b": [0, 1]})]
    )
    for function in (pld.argmin, pld.argmax, pld.cumulative_sum, pld.cumulative_prod):
        with pytest.raises(ValueError, match="axis"):
            function(array)
        function(array, axis=0)


def test_cumulative_functions_follow_the_stored_order():
    array = pld.from_values_and_labels(
        np.array([1.0, 2.0, 3.0]), [pl.DataFrame({"i": [2, 0, 1]})]
    )
    result = pld.cumulative_sum(array)
    np.testing.assert_array_equal(result.values(), [1.0, 3.0, 6.0])
    result_labels = result.labels(0)
    assert result_labels is not None and result_labels["i"].to_list() == [2, 0, 1]
    assert result._labels is array._labels


def test_reductions_to_a_zero_dimensional_array():
    array = pld.from_values_and_labels(
        np.arange(4.0), [pl.DataFrame({"i": np.arange(4)})]
    )
    result = pld.sum(array)
    assert result.ndim == 0
    assert result.labels() == ()
    assert float(result) == 6.0
    kept = pld.sum(array, keepdims=True)
    assert kept.shape() == (1,)
    assert kept.labels(0) is None


def test_lazy_arrays_have_no_reductions_yet():
    lazy = pld.from_values_and_labels(
        np.arange(4.0), [pl.DataFrame({"i": np.arange(4)})], implementation=pld.LAZY
    )
    with pytest.raises(NotImplementedError, match="LazyFrameLabeledArray"):
        pld.sum(lazy)
