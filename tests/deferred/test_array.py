"""Tests of the deferred implementation, beyond the shared table of cases."""

import narwhals as nw
import numpy as np
import polars as pl
import pytest

import polder as pld
from polder.deferred.array import DeferredFrameLabeledArray
from polder.exceptions import DuplicateLabelError, LabelAlignmentError
from polder.indexed import IndexedArray
from polder.protocols.implementations import DEFERRED, EAGER

RNG = np.random.default_rng(0)


def _frames(size_x=4, size_y=3, shuffle=None):
    x = np.arange(size_x)
    y = np.array(list("abcdefgh")[:size_y])
    if shuffle is not None:
        x = np.random.default_rng(shuffle).permutation(x)
        y = np.random.default_rng(shuffle + 1).permutation(y)
    return [pl.DataFrame({"x": x}), pl.DataFrame({"y": y})]


def _pair(seed=0, shape=(4, 3), shuffle=None, values=None):
    """A deferred array and the eager array with the same data."""
    data = np.random.default_rng(seed).normal(size=shape) if values is None else values
    frames = _frames(*shape, shuffle=shuffle)
    deferred = pld.from_values_and_labels(data, frames, implementation=DEFERRED)
    eager = pld.from_values_and_labels(data, frames, implementation=EAGER)
    return deferred, eager


def _assert_same(deferred, eager):
    assert isinstance(deferred, DeferredFrameLabeledArray)
    np.testing.assert_allclose(
        np.asarray(deferred.values()), np.asarray(eager.values())
    )
    assert [
        None if frame is None else frame.to_dict(as_series=False)
        for frame in deferred.labels()
    ] == [
        None if frame is None else frame.to_dict(as_series=False)
        for frame in eager.labels()
    ]


@pytest.fixture
def collect_count(monkeypatch):
    """The number of calls that collect frames."""
    calls = []
    original = DeferredFrameLabeledArray._collect

    def counting(self, frames):
        calls.append(len(frames))
        return original(self, frames)

    monkeypatch.setattr(DeferredFrameLabeledArray, "_collect", counting)
    return calls


def test_operations_do_not_collect(collect_count):
    a, _ = _pair(0)
    b, _ = _pair(1, shuffle=3)
    selected = nw.col("y") != "a"
    result = a + b
    result = result[:, selected]
    result = pld.sin(result) * 2
    result = pld.sum(result, axis=0)
    result = result[nw.col("y") != "b"]
    result = result - pld.sum(b[:, selected][:, nw.col("y") != "b"], axis=0)
    assert collect_count == []
    result.values()
    # One call collects all frames and the checks of the array.
    assert len(collect_count) == 1


def test_values_are_computed_once(collect_count):
    a, _ = _pair(0)
    result = a + a * 2
    result.values()
    result.values()
    result.labels()
    assert len(collect_count) == 1


def test_labels_do_not_gather_values(collect_count):
    a, _ = _pair(0)
    b, _ = _pair(1, shuffle=3)
    result = a + b
    frames = result.labels()
    assert len(collect_count) == 1
    assert [frame.columns for frame in frames] == [["x"], ["y"]]
    assert "result" not in result._cache


def test_shape_collects_row_counts_only(collect_count):
    a, _ = _pair(0)
    result = a[:, nw.col("y") != "a"] + 1
    assert result.shape() == (4, 2)
    assert result.shape() == (4, 2)
    assert len(collect_count) == 1
    assert "result" not in result._cache


def test_chain_matches_eager():
    selected = ["a", "c"]
    arrays = [_pair(seed, shuffle=seed + 10) for seed in range(4)]
    (a, ea), (b, eb), (c, ec), (d, ed) = arrays

    def chain(a, b, c, d):
        result = a + b
        result = result[:, nw.col("y").is_in(selected)]
        result = result + c[:, nw.col("y").is_in(selected)]
        result = result[nw.col("x") % 2 == 0]
        return result * d[nw.col("x") % 2 == 0][:, nw.col("y").is_in(selected)]

    _assert_same(chain(a, b, c, d), chain(ea, eb, ec, ed))


def test_reduction_closes_axes():
    a, ea = _pair(0)
    b, eb = _pair(1, shuffle=5)
    vector = pld.from_values_and_labels(
        np.arange(3.0), [_frames()[1]], implementation=DEFERRED
    )
    eager_vector = pld.convert(vector, implementation=EAGER)

    def function(a, b, vector):
        return pld.sum(a + b, axis=0) * vector + pld.max(a, axis=0)

    _assert_same(function(a, b, vector), function(ea, eb, eager_vector))


@pytest.mark.parametrize("keepdims", [False, True])
@pytest.mark.parametrize("axis", [None, 0, 1, (0, 1)])
@pytest.mark.parametrize("name", ["sum", "mean", "max", "std", "argmax"])
def test_reductions(name, axis, keepdims):
    if name == "argmax" and axis in (None, (0, 1)):
        pytest.skip("`argmax` reduces one axis of an array with several dimensions.")
    a, ea = _pair(0)
    b, eb = _pair(1, shuffle=2)
    function = getattr(pld, name)
    arguments = {"axis": axis, "keepdims": keepdims}
    _assert_same(function(a + b, **arguments), function(ea + eb, **arguments))


def test_reduction_over_labels_uses_eager():
    a, ea = _pair(0)
    result = pld.sum(a, over={1: ["y"]})
    assert isinstance(result, DeferredFrameLabeledArray)
    np.testing.assert_allclose(result.values(), pld.sum(ea, over={1: ["y"]}).values())


def test_frames_with_a_shared_origin():
    a, ea = _pair(0)
    # Two frames with different objects that derive from the same frame.
    first = a[:, nw.col("y") != "c"]
    second = a[:, nw.col("y") != "c"]
    ea_first = ea[:, nw.col("y") != "c"]
    _assert_same(first + second * 2, ea_first + ea_first * 2)
    _assert_same(first + a[:, :2], ea_first + ea[:, :2])


def test_shuffled_operand_is_aligned():
    a, ea = _pair(0)
    b, eb = _pair(1, shuffle=7)
    _assert_same(a - b, ea - eb)
    _assert_same(b - a, eb - ea)


def test_positions_and_slices():
    a, ea = _pair(0)
    order = np.array([2, 0, 3, 3])
    _assert_same(a[order], ea[order])
    _assert_same(
        a[:, np.array([True, False, True])], ea[:, np.array([True, False, True])]
    )
    _assert_same(a[1:, -2:], ea[1:, -2:])
    _assert_same(a[::2], ea[::2])
    _assert_same(a[nw.col("x") > 0][1:], ea[nw.col("x") > 0][1:])
    _assert_same(a[np.array([-1, 0])], ea[np.array([-1, 0])])


def test_integer_and_new_axis_use_eager():
    a, ea = _pair(0)
    _assert_same(a[1], ea[1])
    _assert_same(a[None], ea[None])
    _assert_same(a[:, ::-1], ea[:, ::-1])
    _assert_same(a[{"x": 2}], ea[{"x": 2}])


def test_position_out_of_range():
    a, _ = _pair(0)
    with pytest.raises(IndexError):
        a[np.array([4])].values()
    with pytest.raises(IndexError):
        a[np.array([True, False])].values()


def test_different_labels_raise_when_computed():
    a, _ = _pair(0)
    other = pld.from_values_and_labels(
        np.ones((4, 3)),
        [pl.DataFrame({"x": [0, 1, 2, 9]}), _frames()[1]],
        implementation=DEFERRED,
    )
    result = a + other
    with pytest.raises(LabelAlignmentError):
        result.values()


def test_different_number_of_rows_raise_when_computed():
    a, _ = _pair(0)
    other = pld.from_values_and_labels(
        np.ones((5, 3)),
        [pl.DataFrame({"x": range(5)}), _frames()[1]],
        implementation=DEFERRED,
    )
    with pytest.raises(LabelAlignmentError):
        (a + other).values()


def test_repeated_labels_raise_when_computed():
    a, _ = _pair(0)
    other = pld.from_values_and_labels(
        np.ones((4, 3)),
        [pl.DataFrame({"x": [0, 1, 1, 2]}), _frames()[1]],
        implementation=DEFERRED,
    )
    with pytest.raises(DuplicateLabelError):
        (a + other).values()


def test_different_columns_raise_at_the_operation():
    a, _ = _pair(0)
    other = pld.from_values_and_labels(
        np.ones((4, 3)),
        [pl.DataFrame({"z": range(4)}), _frames()[1]],
        implementation=DEFERRED,
    )
    with pytest.raises(LabelAlignmentError):
        a + other


def test_unaligned_arrays_with_auto_align_off():
    a, ea = _pair(0)
    b, eb = _pair(1, shuffle=3)
    with pld.config.auto_align(False):
        with pytest.raises(LabelAlignmentError):
            (a + b).values()
        _assert_same(a + a, ea + ea)


def test_unlabeled_axis_broadcasts():
    a, ea = _pair(0)
    row = pld.from_values_and_labels(
        np.arange(3.0)[None], [None, _frames()[1]], implementation=DEFERRED
    )
    eager_row = pld.convert(row, implementation=EAGER)
    _assert_same(a + row, ea + eager_row)
    _assert_same(row + a, eager_row + ea)


def test_scalars_and_operators():
    a, ea = _pair(0)
    _assert_same(2 - a, 2 - ea)
    _assert_same(-(a**2), -(ea**2))
    _assert_same(a > 0, ea > 0)
    _assert_same(a.mT.mT, ea)
    _assert_same(pld.moveaxis(a, 0, 1), pld.moveaxis(ea, 0, 1))
    _assert_same(pld.permute_dims(a, (1, 0)), pld.permute_dims(ea, (1, 0)))
    with pytest.raises(TypeError):
        a + "text"


def test_operations_without_a_rule_use_eager():
    a, ea = _pair(0)
    _assert_same(pld.flip(a, axis=0), pld.flip(ea, axis=0))
    _assert_same(pld.cumulative_sum(a, axis=0), pld.cumulative_sum(ea, axis=0))
    _assert_same(pld.matmul(a, a.mT), pld.matmul(ea, ea.mT))
    first, second = pld.broadcast_arrays(a, a)
    assert isinstance(first, DeferredFrameLabeledArray)
    _assert_same(
        pld.concat([a[:2], a[2:]], axis=0), pld.concat([ea[:2], ea[2:]], axis=0)
    )


def test_scalar_conversion_and_properties():
    a, ea = _pair(0)
    total = pld.sum(a)
    assert float(total) == pytest.approx(float(pld.sum(ea)))
    assert a.ndim == 2
    assert a.size() == 12
    assert a.dtype() == np.float64
    assert a.device == "cpu"
    with pytest.raises(TypeError):
        float(a)


def test_dtype_does_not_collect(collect_count):
    a, _ = _pair(0)
    assert (a > 0).dtype() == np.bool_
    assert pld.sum(a * 2, axis=0).dtype() == np.float64
    assert collect_count == []


def test_equals():
    a, ea = _pair(0)
    b, _ = _pair(0)
    assert (a + 1).equals(b + 1)
    assert not (a + 1).equals(b + 2)


def test_conversion_between_implementations():
    a, ea = _pair(0)
    assert pld.convert(a, implementation=DEFERRED) is a
    eager = pld.convert(a + 1, implementation=EAGER)
    _assert_same(a + 1, eager)
    lazy = pld.convert(a, implementation=pld.LAZY)
    back = pld.convert(lazy, implementation=DEFERRED)
    _assert_same(back, ea)


def test_collect_stores_results(collect_count):
    a, _ = _pair(0)
    collected = (a + 1).collect()
    assert len(collect_count) == 1
    collected.values()
    collected.labels()
    assert len(collect_count) == 1


def test_from_frame():
    frame = nw.from_native(pl.DataFrame({"k": ["a", "b"], "value": [1.0, 2.0]}))
    array = pld.from_frame(frame, implementation=DEFERRED)
    assert isinstance(array, DeferredFrameLabeledArray)
    np.testing.assert_allclose(array.values(), [1.0, 2.0])


def test_invalid_creation():
    with pytest.raises(ValueError):
        pld.from_values_and_labels(
            np.zeros((2, 2)), [pl.DataFrame({"x": [0, 1]})], implementation=DEFERRED
        )
    with pytest.raises(ValueError):
        pld.from_values_and_labels(
            np.zeros(3), [pl.DataFrame({"x": [0, 1]})], implementation=DEFERRED
        )
    with pytest.raises(ValueError):
        pld.from_values_and_labels(
            np.zeros(2), [pl.DataFrame({"__order": [0, 1]})], implementation=DEFERRED
        )
    with pytest.raises(ValueError):
        pld.from_values_and_labels(np.zeros(2), [None], implementation=DEFERRED)


def test_zero_dimensions():
    scalar = pld.from_values_and_labels(np.asarray(3.0), [], implementation=DEFERRED)
    assert float(scalar + 1) == 4.0
    assert scalar.shape() == ()


def test_indexed_values_keep_pending_maps():
    data = np.arange(12.0).reshape(4, 3)
    a = pld.from_values_and_labels(
        IndexedArray([data[:2], data[2:]]), _frames(), implementation=DEFERRED
    )
    b = pld.from_values_and_labels(
        IndexedArray([data[:2] * 2, data[2:] * 2]),
        _frames(shuffle=3),
        implementation=DEFERRED,
    )
    order = np.array([2, 0, 3, 1])
    reordered = a[order].values()
    assert isinstance(reordered, IndexedArray)
    assert reordered.has_pending_maps
    np.testing.assert_allclose(np.asarray(reordered), data[order])
    eager = pld.from_values_and_labels(data, _frames(), implementation=EAGER)
    eager_b = pld.from_values_and_labels(
        data * 2, _frames(shuffle=3), implementation=EAGER
    )
    np.testing.assert_allclose(np.asarray((a + b).values()), (eager + eager_b).values())


@pytest.mark.parametrize("backend", ["pandas", "pyarrow", "duckdb"])
def test_other_backends(backend):
    pytest.importorskip(backend)
    frames = _frames()
    if backend in ("pandas", "pyarrow"):
        convert = {"pandas": "to_pandas", "pyarrow": "to_arrow"}[backend]
        frames = [getattr(nw.from_native(frame), convert)() for frame in frames]
        arguments = {}
    else:
        arguments = {"lazy_backend": "duckdb"}
    data = np.arange(12.0).reshape(4, 3)
    a = pld.from_values_and_labels(data, frames, implementation=DEFERRED, **arguments)
    b = pld.from_values_and_labels(data, frames, implementation=DEFERRED, **arguments)
    result = pld.sum(a[:, nw.col("y") != "a"] + b[:, nw.col("y") != "a"], axis=0)
    np.testing.assert_allclose(result.values(), (data[:, 1:] * 2).sum(0))
