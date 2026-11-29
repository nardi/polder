"""Tests of `IndexedArray` against NumPy."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from polder.indexed import IndexedArray, min_chunk_length, override_min_chunk_length

RNG = np.random.default_rng(0)
FIRST = RNG.normal(size=(6, 4))
SECOND = RNG.normal(size=(5, 4))
FULL = np.concatenate([FIRST, SECOND])


@pytest.fixture
def array():
    with override_min_chunk_length(0):
        yield IndexedArray([FIRST, SECOND])


def _assert_equal(actual, expected):
    assert actual.shape == expected.shape
    np.testing.assert_allclose(np.asarray(actual), expected)


KEYS = [
    np.s_[3],
    np.s_[-1],
    np.s_[2:8],
    np.s_[::-2],
    np.s_[7:2:-1],
    np.s_[:, 1],
    np.s_[:, 1:3],
    np.s_[None, 2:9, ..., None],
    np.s_[..., 0],
    np.s_[np.array([3, 1, 9, 0, 3])],
    np.s_[np.array([-1, 0])],
    np.s_[:, np.array([2, 0, 2])],
    np.s_[np.arange(11) % 3 == 0],
    np.s_[np.array([1, 2]), np.array([0, 1])],
    np.s_[np.array([1, 2]), 1],
    np.s_[3, :],
]


@pytest.mark.parametrize("key", KEYS, ids=repr)
def test_getitem(array, key):
    _assert_equal(array[key], FULL[key])


def test_chained_maps_do_not_copy(array):
    first = np.array([3, 1, 9, 0, 3])
    second = np.array([4, 0])
    third = np.array([2, 0])
    result = array[first][second][:, third]
    assert result.has_pending_maps
    _assert_equal(result, FULL[first][second][:, third])


def test_slice_keeps_chunks(array):
    result = array[2:8]
    assert not result.has_pending_maps
    assert result.layout == (4, 2)


def test_slice_of_mapped_axis(array):
    key = np.array([5, 4, 3, 2, 1, 0])
    _assert_equal(array[key][1:4], FULL[key][1:4])


def test_integer_from_mapped_axis(array):
    key = np.array([5, 4, 3, 2, 1, 0])
    _assert_equal(array[key][2], FULL[key][2])


def test_out_of_range_index(array):
    with pytest.raises(IndexError):
        array[np.array([11])]
    with pytest.raises(IndexError):
        array[11]


def test_set_item():
    with override_min_chunk_length(0):
        array = IndexedArray([FIRST.copy(), SECOND.copy()])
        expected = FULL.copy()
        array[np.array([1, 7])] = 0.0
        expected[[1, 7]] = 0.0
        _assert_equal(array, expected)


def test_at(array):
    result = array.at[np.array([1, 7])].add(1.0)
    expected = FULL.copy()
    expected[[1, 7]] += 1.0
    _assert_equal(result, expected)
    # The array that the update starts from is not changed.
    _assert_equal(array, FULL)


@pytest.mark.parametrize(
    "function",
    [
        lambda x: x + 1,
        lambda x: 2 - x,
        lambda x: x * x,
        lambda x: -abs(x),
        lambda x: x > 0,
        lambda x: x**2,
        lambda x: x / 3,
    ],
)
def test_operators(array, function):
    _assert_equal(function(array), function(FULL))


def test_operator_with_numpy_operand(array):
    _assert_equal(array + FULL, FULL * 2)
    _assert_equal(FULL + array, FULL * 2)


def test_operator_keeps_maps(array):
    key = np.array([3, 1, 9, 0])
    result = array[key] + 1
    assert result.has_pending_maps
    _assert_equal(result, FULL[key] + 1)


def test_operator_with_equal_maps_keeps_maps(array):
    key = np.array([3, 1, 9, 0])
    result = array[key] * array[key]
    assert result.has_pending_maps
    _assert_equal(result, FULL[key] ** 2)


def test_operator_with_different_chunks():
    with override_min_chunk_length(0):
        left = IndexedArray([FIRST, SECOND])
        right = IndexedArray([FULL[:3], FULL[3:7], FULL[7:]])
        result = left + right
        assert result.layout == (6, 5)
        _assert_equal(result, FULL * 2)


def test_operator_with_different_maps(array):
    left = array[np.array([3, 1, 9, 0])]
    right = array[np.array([0, 1, 2, 3])]
    _assert_equal(left - right, FULL[[3, 1, 9, 0]] - FULL[[0, 1, 2, 3]])


def test_broadcast_operator(array):
    row = IndexedArray.wrap(FULL[0])
    _assert_equal(array + row, FULL + FULL[0])


def test_in_place_operator(array):
    array += 1
    _assert_equal(array, FULL + 1)


@pytest.mark.parametrize("name", ["sum", "prod", "max", "min", "mean"])
@pytest.mark.parametrize("axis", [None, 0, 1, (0, 1), -1])
@pytest.mark.parametrize("keepdims", [False, True])
def test_reductions(array, name, axis, keepdims):
    namespace = array.__array_namespace__()
    actual = getattr(namespace, name)(array, axis=axis, keepdims=keepdims)
    expected = getattr(np, name)(FULL, axis=axis, keepdims=keepdims)
    _assert_equal(actual, np.asarray(expected))


@pytest.mark.parametrize("name", ["all", "any"])
@pytest.mark.parametrize("axis", [None, 0, 1])
def test_boolean_reductions(array, name, axis):
    namespace = array.__array_namespace__()
    mask = array > 0
    actual = getattr(namespace, name)(mask, axis=axis)
    _assert_equal(actual, np.asarray(getattr(np, name)(FULL > 0, axis=axis)))


def test_reduction_applies_maps_of_reduced_axis(array):
    key = np.array([0, 0, 1])
    namespace = array.__array_namespace__()
    _assert_equal(namespace.sum(array[key], axis=0), FULL[key].sum(0))


def test_reduction_keeps_maps_of_other_axes(array):
    key = np.array([2, 0, 3])
    namespace = array.__array_namespace__()
    result = namespace.sum(array[:, key], axis=0)
    assert result.has_pending_maps
    _assert_equal(result, FULL[:, key].sum(0))


def test_take_with_integers_keeps_maps(array):
    namespace = array.__array_namespace__()
    key = np.array([3, 2])
    result = namespace.take(array, key, axis=1)
    assert result.has_pending_maps
    _assert_equal(result, np.take(FULL, key, axis=1))


def test_axes_functions(array):
    namespace = array.__array_namespace__()
    _assert_equal(namespace.permute_dims(array, (1, 0)), FULL.T)
    _assert_equal(array.mT, FULL.T)
    _assert_equal(array.T, FULL.T)
    _assert_equal(namespace.expand_dims(array, axis=1), FULL[:, None])
    _assert_equal(namespace.squeeze(namespace.expand_dims(array, axis=1), axis=1), FULL)
    _assert_equal(namespace.flip(array, axis=0), FULL[::-1])
    _assert_equal(namespace.flip(array, axis=1), FULL[:, ::-1])
    _assert_equal(namespace.flip(array[np.array([1, 2, 3])], axis=0), FULL[[3, 2, 1]])
    _assert_equal(namespace.moveaxis(array, 0, 1), FULL.T)


def test_concat_joins_chunks(array):
    namespace = array.__array_namespace__()
    result = namespace.concat([array, array[:2]], axis=0)
    assert result.layout == (6, 5, 2)
    _assert_equal(result, np.concatenate([FULL, FULL[:2]]))
    other_axis = namespace.concat([array, array], axis=1)
    _assert_equal(other_axis, np.concatenate([FULL, FULL], axis=1))


def test_fallback_functions(array):
    namespace = array.__array_namespace__()
    _assert_equal(namespace.matmul(array, array.mT), FULL @ FULL.T)
    _assert_equal(namespace.cumulative_sum(array, axis=0), np.cumsum(FULL, axis=0))
    _assert_equal(namespace.argmax(array, axis=1), np.argmax(FULL, axis=1))
    assert namespace.isdtype(array.dtype, "real floating")
    assert namespace.result_type(array, np.float32) == np.float64
    assert namespace.float32 is np.float32


def test_where_and_clip(array):
    namespace = array.__array_namespace__()
    _assert_equal(namespace.where(array > 0, array, 0.0), np.where(FULL > 0, FULL, 0.0))
    _assert_equal(namespace.clip(array, min=-0.5, max=0.5), np.clip(FULL, -0.5, 0.5))


def test_zero_dimensions():
    scalar = IndexedArray([np.asarray(3.0)])
    assert scalar.shape == ()
    assert float(scalar + 1) == 4.0
    assert scalar.chunk_axis is None


def test_empty_chunks_are_removed():
    with override_min_chunk_length(0):
        array = IndexedArray([FIRST, FIRST[:0], SECOND])
        assert array.layout == (6, 5)


def test_short_chunks_are_merged():
    with override_min_chunk_length(None):
        assert IndexedArray([FIRST, SECOND]).layout == (11,)
    with override_min_chunk_length(0):
        assert IndexedArray([FIRST, SECOND]).layout == (6, 5)


def test_default_limits():
    with override_min_chunk_length(None):
        assert min_chunk_length(np) == 8192
        assert min_chunk_length(jnp) == 2**20


def test_invalid_buffers():
    with pytest.raises(ValueError):
        IndexedArray([])
    with pytest.raises(ValueError):
        IndexedArray([FIRST, SECOND.astype(np.float32)])
    with pytest.raises(ValueError):
        IndexedArray([FIRST, SECOND[:, :2]])


def test_numpy_conversion(array):
    np.testing.assert_allclose(np.asarray(array), FULL)
    np.testing.assert_allclose(np.floor(array), np.floor(FULL))


def test_jax_buffers():
    with override_min_chunk_length(0):
        array = IndexedArray([jnp.asarray(FIRST), jnp.asarray(SECOND)])
    key = np.array([3, 1, 9, 0])
    result = array[key] * 2
    assert isinstance(result.compute(), jax.Array)
    np.testing.assert_allclose(np.asarray(result), FULL[key] * 2, rtol=1e-6)
    updated = array.at[key].set(0.0)
    assert np.all(np.asarray(updated)[key] == 0.0)


def _gather_count(function, *arguments):
    return str(jax.make_jaxpr(function)(*arguments)).count("gather")


def test_chained_takes_make_one_gather_in_jax():
    with override_min_chunk_length(0):
        array = IndexedArray([jnp.asarray(FIRST), jnp.asarray(SECOND)])
    first, second = np.array([3, 1, 9, 0, 3]), np.array([4, 0])
    assert _gather_count(lambda x: x[first][second].compute(), array) == 1
    # The pending maps of one array reach one gather for each array that uses them.
    assert _gather_count(lambda x: (x[first] + 1)[second].compute(), array) == 1


def test_jit_with_pytree():
    with override_min_chunk_length(0):
        array = IndexedArray([jnp.asarray(FIRST), jnp.asarray(SECOND)])
    key = np.array([3, 1, 9, 0])

    @jax.jit
    def function(x):
        return (x * 2).compute()

    np.testing.assert_allclose(
        np.asarray(function(array[key])), FULL[key] * 2, rtol=1e-6
    )
    # The result of a jitted function can be an `IndexedArray`.
    result = jax.jit(lambda x: x + 1)(array[key])
    assert isinstance(result, IndexedArray)
    assert result.has_pending_maps
    np.testing.assert_allclose(np.asarray(result), FULL[key] + 1, rtol=1e-6)
